import atexit
from typing import Any, Dict, Optional

from .distributed import get_machine_local_and_dist_rank


class WandbLogger:
    """
    Weights & Biases scalar logger with the ``log(name, data, step)`` interface of TensorBoardLogger.

    Only rank 0 logs; logging is disabled if wandb cannot be imported or initialized.
    """
    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self._run = None
        _, rank = get_machine_local_and_dist_rank()
        if rank == 0:
            try:
                import wandb

                self._run = wandb.init(project=project, name=name, config=config or {}, reinit=True, **kwargs)
            except Exception as error:
                print(f"[WandbLogger] wandb logging disabled: {error}")
        atexit.register(self.close)

    def log(self, name: str, data: Any, step: int) -> None:
        if self._run is not None:
            self._run.log({name: data}, step=step)

    def close(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None
