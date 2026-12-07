import os
import logging
from datetime import datetime, timezone
from uuid import uuid4

from openlineage.client import OpenLineageClient
from openlineage.client.run import RunEvent, Run, Job, Dataset, RunState
from openlineage.client.transport import HttpConfig, HttpTransport

logger = logging.getLogger(__name__)

MARQUEZ_URL = os.getenv("MARQUEZ_URL", "http://localhost:5012")
NAMESPACE = "road-sign-detection"
PRODUCER = "road-sign-reflectivity-mlops"

client = OpenLineageClient(
    transport=HttpTransport(
        config=HttpConfig(url=MARQUEZ_URL, timeout=5)
    )
)


def emit_event(job_name, run_id, event_type, inputs=None, outputs=None):
    event = RunEvent(
        eventType=event_type,
        eventTime=datetime.now(timezone.utc).isoformat(),
        run=Run(runId=run_id),
        job=Job(namespace=NAMESPACE, name=job_name),
        producer=PRODUCER,
        inputs=[
            Dataset(namespace=NAMESPACE, name=name)
            for name in (inputs or [])
        ],
        outputs=[
            Dataset(namespace=NAMESPACE, name=name)
            for name in (outputs or [])
        ],
    )

    try:
        client.emit(event)
        logger.info("OpenLineage event sent: %s - %s", job_name, event_type)
        return True
    except Exception:
        logger.exception("OpenLineage event delivery failed: %s", job_name)
        return False


def start_run(job_name, inputs=None):
    run_id = str(uuid4())
    emit_event(job_name, run_id, RunState.START, inputs=inputs)
    return run_id


def complete_run(job_name, run_id, outputs=None):
    return emit_event(
        job_name, run_id, RunState.COMPLETE, outputs=outputs
    )


def fail_run(job_name, run_id, inputs=None, outputs=None):
    return emit_event(job_name, run_id, RunState.FAIL, inputs=inputs, outputs=outputs)
