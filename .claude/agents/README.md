# Claude Code Agents

This directory contains agent configurations for specialized code review and analysis tasks.

## Code Reviewer Agent

**Location:** `code-reviewer.md` / `code-reviewer.py`

**Purpose:** Review Python code for bugs, readability, and best practices.

**Mode:** Read-only (no file modifications)

### How to Use

#### Method 1: Invoke directly in Claude Code

```python
# In your Claude Code chat, ask for a code review:
"@code-reviewer Review the hybrid_retrieval_engine.py file for bugs and readability"
```

#### Method 2: Spawn as subagent

```python
from claude_code import spawn_agent

agent = spawn_agent(
    prompt="Review hybrid_retrieval_engine.py for bugs and readability",
    agent_type="read-only",
    name="code-reviewer"
)
```

### Review Output Format

The agent reports findings as:

```
**[CRITICAL]** Index out of bounds in sparse_retrieve (hybrid_retrieval_engine.py:72)
- Description: When sparse_results has fewer indices than expected, the code accesses all_ids[idx] without bounds checking
- Suggested fix: Add validation: if idx < len(all_ids):
- Impact: Can cause IndexError crash during hybrid retrieval

**[MEDIUM]** Unclear variable name (hybrid_retrieval_engine.py:45)
- Description: Variable `rrf_k` is not immediately clear to new readers
- Suggested fix: Rename to `rrf_rank_offset` or add docstring explaining it's the constant in RRF formula
- Impact: Reduces code readability for future maintainers
```

### Configuration Files

- **code-reviewer.md** — Human-readable agent instructions
- **code-reviewer.py** — Python configuration and factory function

### Severity Levels

- **CRITICAL** — Bugs causing crashes, data loss, or security issues
- **HIGH** — Logic errors breaking functionality
- **MEDIUM** — Readability and maintainability issues
- **LOW** — Minor improvements or style inconsistencies

## Future Agents

To add more agents, create:
1. `agent-name.md` — Instructions
2. `agent-name.py` — Configuration
3. Update this README

