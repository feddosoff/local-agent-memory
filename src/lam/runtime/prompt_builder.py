from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Sequence

from lam.clients.llm import LLMMessage
from lam.config import estimate_tokens
from lam.memory.models import MemoryNode, TaskWorkingState


@dataclass(frozen=True)
class PromptPacket:
    messages: list[dict[str, Any]]
    zone0_digest: str
    zone0_tokens: int
    zone1_tokens: int
    zone2_tokens: int
    zone1_digest: str = ""

    @property
    def total_tokens(self) -> int:
        return self.zone0_tokens + self.zone1_tokens + self.zone2_tokens


class ThreeZonePromptBuilder:
    """Enforces KV-cache prefix immutability via strict 3-zone prompt ordering:

    - Zone 0 (Immutable Session Prefix): System Prompt + deterministic tool schemas + Frozen HEAD index.
      ZERO volatile fields (no timestamps, UUIDs, step numbers). Verified by SHA-256 on every step.
    - Zone 1 (Epoch State Block): Task goal + Session Overlay + Failure Cards + workspace snapshot.
      Rewritten ONLY on Epoch Rebasing (resets Zone 2 while keeping Zone 0 KV cache 100% hot).
    - Zone 2 (Append-only Working Tail): Current epoch messages + dynamically routed memory nodes
      appended strictly at the tail.
    """

    def __init__(
        self,
        *,
        system_instructions: str,
        frozen_head_sha: str,
        frozen_index_md: str,
        tools: Sequence[dict[str, Any]] = (),
        thinking_policy: str = "keep_within_epoch",
    ) -> None:
        self.thinking_policy = thinking_policy
        self.tools = tuple(
            sorted(tools, key=lambda t: t.get("function", {}).get("name", ""))
        )

        # Build Zone 0 ONCE at session start — never mutated afterwards
        zone0_parts = [system_instructions.strip()]
        if frozen_index_md.strip():
            zone0_parts.append(
                f"\n\n<!-- FROZEN_MEMORY_HEAD:{frozen_head_sha[:12]} -->\n"
                f"{frozen_index_md.strip()}"
            )
        self._zone0_content = "\n".join(zone0_parts)
        self._zone0_message: dict[str, Any] = {
            "role": "system",
            "content": self._zone0_content,
        }
        canonical_tools = json.dumps(self.tools, sort_keys=True, ensure_ascii=False)
        self.zone0_digest = hashlib.sha256(
            (self._zone0_content + "\n---\n" + canonical_tools).encode("utf-8")
        ).hexdigest()
        self._zone0_tokens = estimate_tokens(self._zone0_content) + estimate_tokens(canonical_tools)
        # Cache rendered Zone 1 per (epoch_idx, use_three_zones) so edits within an epoch never bust KV cache
        self._zone1_by_epoch: dict[tuple[int, bool], tuple[str, str, int]] = {}

    def build(
        self,
        *,
        working_state: TaskWorkingState,
        epoch_idx: int,
        epoch_messages: Sequence[LLMMessage],
        routed_nodes_this_step: Sequence[MemoryNode] = (),
        step_hint: str = "",
        use_three_zones: bool = True,
    ) -> PromptPacket:
        keep_reasoning = self.thinking_policy == "keep_within_epoch"
        messages: list[dict[str, Any]] = [dict(self._zone0_message)]

        # Zone 1: Epoch State (frozen within the same epoch_idx; refreshed only on Epoch Rebase)
        zone1_key = (epoch_idx, use_three_zones)
        if zone1_key not in self._zone1_by_epoch:
            if use_three_zones:
                rendered_z1 = working_state.render_epoch_block(epoch_idx)
            else:
                parts = [f"Goal: {working_state.goal}"]
                if working_state.constraints:
                    parts.append("Constraints:\n" + "\n".join(f"- {c}" for c in working_state.constraints))
                env_facts = [f.render() for f in working_state.overlay_facts if f.key == "env_probe"]
                if env_facts:
                    parts.append("Environment:\n" + "\n".join(env_facts))
                rendered_z1 = "\n\n".join(parts)
            z1_digest = hashlib.sha256(rendered_z1.encode("utf-8")).hexdigest()
            z1_tokens = estimate_tokens(rendered_z1)
            self._zone1_by_epoch[zone1_key] = (rendered_z1, z1_digest, z1_tokens)
        zone1_text, zone1_digest, zone1_tokens = self._zone1_by_epoch[zone1_key]
        messages.append({"role": "user", "content": zone1_text})

        # Zone 2: Append-only tail of current epoch
        zone2_tokens = 0
        for msg in epoch_messages:
            d = msg.to_openai_dict(keep_reasoning=keep_reasoning)
            messages.append(d)
            zone2_tokens += estimate_tokens(str(d.get("content") or ""))
            if keep_reasoning and d.get("reasoning_content"):
                zone2_tokens += estimate_tokens(str(d["reasoning_content"]))

        # Append dynamically routed Level-2 memory nodes strictly at the tail (never inside Zone 0!)
        tail_additions: list[str] = []
        if routed_nodes_this_step:
            tail_additions.append("## Retrieved Memory Nodes (Level 2)")
            for node in routed_nodes_this_step:
                tail_additions.append(
                    f"### `{node.slug}` ({node.id}, {node.kind.value}, status={node.status.value})\n"
                    f"{node.body.strip()}"
                )
        if step_hint:
            tail_additions.append(step_hint)

        if tail_additions:
            tail_block = "\n\n".join(tail_additions)
            messages.append({"role": "user", "content": tail_block})
            zone2_tokens += estimate_tokens(tail_block)

        # Hard invariant assertions: Zone 0 and current-epoch Zone 1 prefix bytes never changed
        assert messages[0]["content"] == self._zone0_content, "KV-cache Zone 0 prefix mutated!"
        assert messages[1]["content"] == zone1_text, "KV-cache Zone 1 prefix mutated within epoch!"

        return PromptPacket(
            messages=messages,
            zone0_digest=self.zone0_digest,
            zone0_tokens=self._zone0_tokens,
            zone1_tokens=zone1_tokens,
            zone2_tokens=zone2_tokens,
            zone1_digest=zone1_digest,
        )
