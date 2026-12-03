import logging

import os
import json
from datetime import datetime


logger = logging.getLogger(__name__)


def create_execution_folder(
    base_dir: str = "output",
) -> str:
    """
    Create a timestamped execution folder and all standard subfolders.

    Args:
        base_dir: Base directory (default: "results")

    Returns:
        JSON string with the execution folder path.
    """
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    execution_folder = os.path.join(base_dir, timestamp)


    os.makedirs(execution_folder, exist_ok=True)

    return json.dumps({
        "execution_folder": execution_folder,
        "created": datetime.now().isoformat()
    }, indent=2)
