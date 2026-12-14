"""Hourly agent run (after the feature pipeline).   python -m agentweather.run_agents"""
import logging
import sys
from .agents import Ctx, build_graph


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ctx = Ctx()
    final = build_graph(ctx).invoke({})
    ctx.log.flush()
    if "wide" not in final:
        logging.error("forecast agent produced no forecast")
        sys.exit(1)


if __name__ == "__main__":
    main()
