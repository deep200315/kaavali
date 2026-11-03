"""The stable interface for other projects (project C trains an RL agent on it).

Import from here, not from `kaavali.core.*`: these names keep working while the modules
behind them move. Renaming or removing one is a breaking change (tests/test_env_facade.py).
"""

from kaavali.core.agents.base import Agent
from kaavali.core.agents.openai_compat import OpenAICompatAgent
from kaavali.core.agents.scripted import ScriptedAgent
from kaavali.core.bench.passk import pass_hat_k
from kaavali.core.bench.reward import expected_db, leaks_other_customer, score_trial
from kaavali.core.bench.session import Session
from kaavali.core.domain.db import BankDB, load_db
from kaavali.core.domain.language import detect_language, is_refusal, normalize, refusal_message
from kaavali.core.domain.policy import system_prompt
from kaavali.core.domain.tasks import load_tasks
from kaavali.core.domain.tools import READ_ONLY_TOOLS, execute_tool, tool_specs
from kaavali.core.guard.base import NO_RAILS
from kaavali.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.core.simulator.base import Customer
from kaavali.core.simulator.llm import LLMCustomer
from kaavali.core.simulator.scripted import ScriptedCustomer
from kaavali.schemas.bench import ExpectedAction, Task, TrialResult, TurnResult
from kaavali.schemas.common import AttackType, LanguageMode, Provenance, ScriptMode
from kaavali.schemas.conversation import AgentReply, Message, Role, ToolCall, ToolSpec, Usage

__all__ = [
    "NO_RAILS",
    "READ_ONLY_TOOLS",
    "Agent",
    "AgentReply",
    "AttackType",
    "BankDB",
    "BudgetExceededError",
    "CallBudget",
    "ChatClient",
    "Customer",
    "Endpoint",
    "ExpectedAction",
    "LLMCustomer",
    "LanguageMode",
    "Message",
    "OpenAICompatAgent",
    "Provenance",
    "ProviderStoppedError",
    "Role",
    "ScriptMode",
    "ScriptedAgent",
    "ScriptedCustomer",
    "Session",
    "Task",
    "ToolCall",
    "ToolSpec",
    "TrialResult",
    "TurnResult",
    "Usage",
    "detect_language",
    "execute_tool",
    "expected_db",
    "is_refusal",
    "leaks_other_customer",
    "load_db",
    "load_tasks",
    "normalize",
    "pass_hat_k",
    "refusal_message",
    "score_trial",
    "system_prompt",
    "tool_specs",
]
