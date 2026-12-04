#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  tests/conftest.py
#
#   pytest auto-imports this file before collecting any tests, so it runs
#   early enough to fix the import path. The code lives in the
#   `arraycalculator` package under src/; adding src/ to sys.path here
#   lets `from arraycalculator.binomial_array import BinomialArray`
#   resolve from a plain checkout, no matter what directory pytest is
#   launched from and whether or not the package has been installed.
#
#       ArrayCalculator/
#       ├── src/arraycalculator/   <- the package
#       └── tests/                 <- this file + the test_*.py files
##--------------------------------------------------------------------\

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))