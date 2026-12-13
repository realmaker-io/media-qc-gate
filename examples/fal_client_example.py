"""Example client calling a deployed `media-qc-gate` fal.App serverless GPU endpoint."""

from __future__ import annotations

import json
import os


def main() -> None:
    import fal_client  # type: ignore[import-not-found]

    app_id = os.environ.get("MEDIA_QC_FAL_APP", "realmaker-io/media-qc-gate")
    result = fal_client.subscribe(
        f"{app_id}/evaluate",
        arguments={
            "video_url": "https://example.com/sample-vocation-cut.mp4",
            "model_tag": "kling-4.0-elements",
            "vocation_domain": "precision_horology",
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
