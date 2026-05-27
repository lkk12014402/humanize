"""Configuration for Deep Research Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for a single model role."""
    model: str
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 16384
    effort: Optional[str] = None  # reasoning effort for o-series models


@dataclass
class SearchConfig:
    """Configuration for web search."""
    tavily_api_key: str = ""
    max_results_per_query: int = 5
    search_depth: str = "advanced"  # "basic" or "advanced"
    include_raw_content: bool = True


@dataclass
class ModelsConfig:
    """Model assignments for the Agent-based architecture."""
    # Orchestrator: the main agent that plans, searches, and writes
    orchestrator: ModelConfig = field(default_factory=lambda: ModelConfig(
        model="minimax-m2.7", temperature=0.3, max_tokens=16384
    ))
    # Reviewer: evaluates report quality
    reviewer: ModelConfig = field(default_factory=lambda: ModelConfig(
        model="minimax-m2.7", temperature=0.2, max_tokens=4096
    ))
    # Rewriter: improves report based on feedback (16384 = ~8000 Chinese chars, sufficient for full report)
    rewriter: ModelConfig = field(default_factory=lambda: ModelConfig(
        model="minimax-m2.7", temperature=0.3, max_tokens=16384
    ))
    # Researcher (for ensemble mode sub-agents)
    researcher: ModelConfig = field(default_factory=lambda: ModelConfig(
        model="minimax-m2.7", temperature=0.4, max_tokens=8192
    ))


@dataclass
class PipelineConfig:
    """Configuration for the research pipeline."""
    # Agent behavior
    search_budget: int = 20  # max web_search calls
    search_max_results: int = 5  # results per search call
    agent_max_iterations: int = 30  # max tool-call rounds for orchestrator
    max_revisions: int = 2  # max review→rewrite cycles

    # v0.4: Multi-agent specialist mode
    use_specialists: bool = True  # Enable parallel specialist sub-agents
    max_specialists_per_query: int = 4  # Max concurrent specialists
    specialist_search_budget: int = 8  # Search budget per specialist

    # Report constraints
    min_report_length: int = 5000  # target min words
    max_report_length: int = 8000  # target max words

    # Legacy pipeline model assignments (for backward compat)
    planner: Optional[ModelConfig] = None
    researcher: Optional[ModelConfig] = None
    writer: Optional[ModelConfig] = None
    reviewer: Optional[ModelConfig] = None

    # Specialist types (for ensemble sub-agents)
    specialist_types: list[str] = field(default_factory=lambda: [
        "evidence-gatherer",
        "mechanism-explorer",
        "comparator",
        "critic",
        "horizon-scanner",
    ])
    max_search_calls_per_specialist: int = 5
    max_review_iterations: int = 2
    min_sections: int = 4


@dataclass
class EnsembleConfig:
    """Configuration for ensemble mode."""
    enabled: bool = False
    merger: ModelConfig = field(default_factory=lambda: ModelConfig(model="minimax-m2.7", max_tokens=16384))
    # Each pipeline can have slightly different configs for diversity
    pipeline_a: Optional[PipelineConfig] = None
    pipeline_b: Optional[PipelineConfig] = None


@dataclass
class RewriteConfig:
    """Configuration for the rewrite enhancement step."""
    enabled: bool = True
    model: ModelConfig = field(default_factory=lambda: ModelConfig(model="minimax-m2.7", max_tokens=16384))
    # AI-Q style: rewrite should increase length by recovering dropped evidence
    min_length_ratio: float = 0.9  # reject rewrite if shorter than 90% of original


@dataclass
class DeepResearchConfig:
    """Top-level configuration for Deep Research Agent.

    Supports two modes:
    1. Agent mode (default): OrchestratorAgent with tool-calling via AgentRunner
    2. Legacy mode: Pre-orchestrated pipeline (pipeline.py)
    """
    # Mode selection
    mode: str = "agent"  # "agent" (tool-calling) or "legacy" (pre-orchestrated)

    # Model assignments (Agent mode)
    models: ModelsConfig = field(default_factory=ModelsConfig)

    # Search
    search: SearchConfig = field(default_factory=SearchConfig)

    # Pipeline parameters
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    # Ensemble
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)

    # Rewrite
    rewrite: RewriteConfig = field(default_factory=RewriteConfig)

    # Output
    output_dir: str = "./output"
    output_format: str = "markdown"  # "markdown" or "jsonl" (DRB format)

    # P0: Timeout (seconds) for entire pipeline (3600s for multi-agent mode)
    timeout_seconds: float = 3600.0

    # P0: API request timeout (seconds) for individual LLM calls
    # Minimax with long outputs (64K tokens) needs long timeout
    api_request_timeout: float = 3600.0

    # P0: Retry configuration
    retry_max_retries: int = 5
    retry_initial_delay: float = 1.0
    retry_backoff_factor: float = 2.0

    # Logging
    verbose: bool = False
    log_dir: str = "./logs"

    # Convenience
    @property
    def tavily_api_key(self) -> str:
        return self.search.tavily_api_key

    @classmethod
    def from_dict(cls, d: dict) -> "DeepResearchConfig":
        """Create config from a dictionary (e.g., parsed JSON/TOML/YAML)."""
        config = cls()

        config.mode = d.get("mode", "agent")

        if "models" in d:
            mc = d["models"]
            if "orchestrator" in mc:
                config.models.orchestrator = ModelConfig(**mc["orchestrator"])
            if "reviewer" in mc:
                config.models.reviewer = ModelConfig(**mc["reviewer"])
            if "rewriter" in mc:
                config.models.rewriter = ModelConfig(**mc["rewriter"])
            if "researcher" in mc:
                config.models.researcher = ModelConfig(**mc["researcher"])

        if "search" in d:
            config.search = SearchConfig(**d["search"])

        if "pipeline" in d:
            pc = d["pipeline"]
            for k in ("search_budget", "search_max_results", "agent_max_iterations",
                      "max_revisions", "min_report_length", "max_report_length",
                      "use_specialists", "max_specialists_per_query",
                      "specialist_search_budget",
                      "specialist_types", "max_search_calls_per_specialist",
                      "max_review_iterations", "min_sections"):
                if k in pc:
                    setattr(config.pipeline, k, pc[k])
            # Legacy model assignments
            if "planner" in pc:
                config.pipeline.planner = ModelConfig(**pc["planner"])
            if "researcher" in pc:
                config.pipeline.researcher = ModelConfig(**pc["researcher"])
            if "writer" in pc:
                config.pipeline.writer = ModelConfig(**pc["writer"])
            if "reviewer" in pc:
                config.pipeline.reviewer = ModelConfig(**pc["reviewer"])

        if "ensemble" in d:
            ec = d["ensemble"]
            config.ensemble.enabled = ec.get("enabled", False)
            if "merger" in ec:
                config.ensemble.merger = ModelConfig(**ec["merger"])

        if "rewrite" in d:
            rc = d["rewrite"]
            config.rewrite.enabled = rc.get("enabled", True)
            if "model" in rc:
                config.rewrite.model = ModelConfig(**rc["model"])

        if "output_dir" in d:
            config.output_dir = d["output_dir"]
        if "output_format" in d:
            config.output_format = d["output_format"]
        if "timeout_seconds" in d:
            config.timeout_seconds = float(d["timeout_seconds"])
        if "api_request_timeout" in d:
            config.api_request_timeout = float(d["api_request_timeout"])
        if "retry_max_retries" in d:
            config.retry_max_retries = int(d["retry_max_retries"])
        if "retry_initial_delay" in d:
            config.retry_initial_delay = float(d["retry_initial_delay"])
        if "retry_backoff_factor" in d:
            config.retry_backoff_factor = float(d["retry_backoff_factor"])
        if "verbose" in d:
            config.verbose = d["verbose"]
        if "log_dir" in d:
            config.log_dir = d["log_dir"]

        return config
