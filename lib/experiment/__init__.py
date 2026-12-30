"""Shared experiment execution, storage, and campaign infrastructure."""

from lib.experiment.campaign import (
    CampaignExecutionError,
    CampaignResult,
    execute_campaign,
    load_campaign_result,
)
from lib.experiment.execute import execute_run
from lib.experiment.spec import (
    CampaignSpec,
    RawRunResult,
    RunSpec,
    TargetRef,
)

__all__ = [
    "CampaignExecutionError",
    "CampaignResult",
    "CampaignSpec",
    "RawRunResult",
    "RunSpec",
    "TargetRef",
    "execute_campaign",
    "execute_run",
    "load_campaign_result",
]
