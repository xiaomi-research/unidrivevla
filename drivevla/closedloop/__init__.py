"""Unified closed-loop simulator protocol bridges for DriveVLA.

Supported protocols:
- ``neuroncap``: NeuroNCAP HTTP Model Node (``drivevla.serve`` / ``neuro_ncap.py``)
- ``alpasim``: AlpaSim gRPC EgodriverService (``alpasim.py``)
- ``hugsim``: HUGSIM local FIFO client (``hugsim.py`` / ``hugsim_client.py``)
- ``bench2drive``: Bench2Drive CARLA Leaderboard agent (``bench2drive.py``)
- ``lead``: LEAD CARLA RPC server + Leaderboard runner (``lead.py`` / ``lead_server.py`` / ``lead_runner.py``)
"""

from __future__ import annotations

from typing import Optional, Sequence

PROTOCOLS = ("neuroncap", "alpasim", "hugsim", "bench2drive", "lead")
SERVER_PROTOCOLS = ("neuroncap", "alpasim", "lead")


def serve_protocol(protocol: str, argv: Optional[Sequence[str]] = None) -> int:
    """Dispatch to a server-backed closed-loop protocol entrypoint."""
    name = str(protocol).strip().lower()
    args = list(argv) if argv is not None else []
    if name == "neuroncap":
        from drivevla.serve import main as serve_main

        serve_main(args)
        return 0
    if name == "alpasim":
        from drivevla.closedloop.alpasim import main as alpasim_main

        return int(alpasim_main(args) or 0)
    if name == "lead":
        from drivevla.closedloop.lead_server import main as lead_main

        return int(lead_main(args) or 0)
    raise ValueError(f"unsupported server protocol {protocol!r}; choose one of {SERVER_PROTOCOLS}")


__all__ = ["PROTOCOLS", "SERVER_PROTOCOLS", "serve_protocol"]
