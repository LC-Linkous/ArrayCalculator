##--------------------------------------------------------------------\
#   ArrayCalculator  arraycalculator/__main__.py
#
#   `python -m arraycalculator <subcommand> ...`
##--------------------------------------------------------------------\

from .array_calculator import main

if __name__ == "__main__":
    main()

# CLI examples:
# Binomial array, print variables:
# python -m arraycalculator binomial_array -N 6 -f 3e9
#
# Dolph-Tschebyscheff array with -26 dB sidelobes:
# python -m arraycalculator dolph_tschebyscheff -N 10 -sll 26 --norm edge
#
# Triangular taper, save a polar plot to a file (no display needed):
# python -m arraycalculator triangular_array -N 16 --save tri.png --plot-style polar
#
# Hamming taper, rectangular plot in a window:
# python -m arraycalculator hamming_array -N 20 --plot --plot-style rect
#
# Export the radiation pattern to CSV:
# python -m arraycalculator dolph_tschebyscheff -N 8 -sll 25 --csv pattern.csv
#
# Taylor n-bar array with -30 dB near-in sidelobes, nbar = 6:
# python -m arraycalculator taylor_array -N 20 -sll 30 -nbar 6 --verbose
#
# Return Variables instead of printing:
# python -m arraycalculator binomial_array -N 6 --variable_return
