"""Portable W8 check-in adapter. No physical actions, sensor reads, or models.

The native device application can reuse these classes with its own live OAuth
session and a separately enrolled execution credential. The pilot CLI requests
both credentials interactively, never persists them or reads them from argv.
"""
import argparse
import getpass
import warnings

from .worker_client import Client, Transport, TOKEN, JOB, Halt, Refused, endpoint

PATH = "/api/devices/v1/work"
CAPABILITY = "device.check_in"


class DeviceTransport(Transport):
    def __init__(self, issuer, worker_token, device_token):
        super().__init__(issuer, worker_token)
        if not isinstance(device_token, str) or not TOKEN.fullmatch(device_token):
            raise ValueError("invalid device credential")
        self.url = endpoint(issuer).rsplit("/api/workers/v1", 1)[0] + PATH
        self._device_token = device_token

    def _headers(self):
        return {"Authorization": "Bearer " + self._device_token,
                "X-INFINITO-Worker": self._token,
                "Content-Type": "application/json", "Accept": "application/json"}


class CheckIn:
    def __init__(self, worker, job_id):
        if not isinstance(worker, str) or not JOB.fullmatch(worker):
            raise ValueError("invalid device worker")
        if not isinstance(job_id, str) or not JOB.fullmatch(job_id):
            raise ValueError("invalid approved job")
        self.worker = worker
        self.job_id = job_id

    def run(self, job, checkpoint):
        if (job["id"] != self.job_id or job.get("worker") != self.worker
                or job["spec"].get("capability") != CAPABILITY
                or job["spec"].get("project") != "device:" + self.worker
                or job["spec"].get("trigger") != "direct"):
            raise Refused("not an authorized check-in for this device")
        checkpoint()
        # Completion is only evidence that the authenticated client responded,
        # not that a physical device acted or that any sensor is healthy.
        return "completed", None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issuer")
    parser.add_argument("worker")
    parser.add_argument("job_id")
    args = parser.parse_args(argv)
    try:
        adapter = CheckIn(args.worker, args.job_id)
        endpoint(args.issuer)
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            worker_token = getpass.getpass("Dedicated device worker credential: ")
            device_token = getpass.getpass("Live device OAuth access credential: ")
        client = Client(DeviceTransport(args.issuer, worker_token, device_token),
                        args.worker, adapter)
        del worker_token, device_token
        return 0 if client.once() else 2
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, Halt, getpass.GetPassWarning):
        print("Device check-in stopped. Review the owner queue before retrying.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
