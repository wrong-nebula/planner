#!/usr/bin/env python3
"""Drop-in stdio MCP entrypoint for the cross-engine Goal Planner (`achieve`)."""

from planner.server import main

if __name__ == "__main__":
    main(prefix="goal-planner-")
