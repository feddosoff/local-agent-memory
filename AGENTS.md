# Local Agent Memory — проектные правила

- Проект реализует Compound AI-харнес поверх существующего локального `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` (`C:\ai\agent-env`, порт `8080`) и prefill-only десайдера `Laya-Q8_0.gguf` (`llama-server` `/v1/systemone`, порт `8082`, CPU `-ngl 0 -cram 0`).
- Не изменять и не ломать файлы внутри `C:\ai\agent-env` — использовать его бинарник `bin\current\llama-server.exe` и запущенный сервер `:8080` в режиме только чтения / HTTP API.
- Единственный Source of Truth памяти — Markdown-файлы в Git (`memory/index.md` + `memory/nodes/*.md`). SQLite FTS5 (`memory/.cache/index.sqlite`) всегда перестраивается детерминированно по `git rev-parse HEAD`.
- Жёсткий инвариант KV-кэша: `Zone 0` (System Prompt + отсортированные tool schemas + замороженный `HEAD` индекс) никогда не меняется в ходе сессии и не содержит volatile-полей (времени, UUID, счётчиков шагов).
- Все проверки и бенчмарки запускаются в `--strict-local` (без эскалации на облачные модели).
