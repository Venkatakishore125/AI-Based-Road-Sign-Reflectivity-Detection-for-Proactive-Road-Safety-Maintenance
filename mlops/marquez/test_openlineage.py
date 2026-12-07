from datetime import datetime, timezone
from uuid import uuid4

from openlineage.client import OpenLineageClient
from openlineage.client.run import RunEvent, Run, Job, RunState
from openlineage.client.transport import HttpConfig, HttpTransport

client = OpenLineageClient(
    transport=HttpTransport(
        config=HttpConfig(url="http://localhost:5012")
    )
)

run_id = str(uuid4())

job = Job(
    namespace="road-sign-detection",
    name="lineage-connectivity-test"
)

def send_event(event_type):
    event = RunEvent(
        eventType=event_type,
        eventTime=datetime.now(timezone.utc).isoformat(),
        run=Run(runId=run_id),
        job=job,
        producer="road-sign-reflectivity-mlops",
    )
    client.emit(event)
    print(f"Successfully sent: {event_type}")

send_event(RunState.START)
send_event(RunState.COMPLETE)

print("Marquez OpenLineage test completed!")