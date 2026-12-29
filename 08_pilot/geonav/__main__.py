"""python -m geonav {probe,train,episodes,evaluate,report,benchmark} --help

Keep this file free of imports at the top: simulator workers would otherwise load torch too.
"""

COMMANDS = {
    "probe": "geonav.probe",
    "train": "geonav.train",
    "episodes": "geonav.evaluate",
    "evaluate": "geonav.evaluate",
    "report": "geonav.report",
    "benchmark": "geonav.benchmark",
}

if __name__ == "__main__":
    import importlib
    import sys

    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    name = sys.argv.pop(1)
    module = importlib.import_module(COMMANDS[name])
    (module.main_episodes if name == "episodes" else module.main)()
