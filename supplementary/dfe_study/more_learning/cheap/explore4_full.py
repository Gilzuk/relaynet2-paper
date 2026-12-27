"""The expensive receiver of ../explore4.py under another module name"""
import importlib.util; from pathlib import Path
_s = importlib.util.spec_from_file_location('full4', Path(__file__).resolve().parent.parent / 'explore4.py'); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m); looks, Net = _m.looks, _m.Net; _m.MU[40] = .1
