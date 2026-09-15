# USAGE
# python 02_home.py --angle1 3 --angle2 4
import math
import argparse

ap = argparse.ArgumentParser()
# type=float makes argparse check each value itself: "abc" stops with a clear
# error before the maths runs. (A retry loop cannot help here -- the command
# line never changes, so it would print the same error forever.)
ap.add_argument("-n1", "--angle1", type=float, required=True,
                help="length of the first short side")
ap.add_argument("-n2", "--angle2", type=float, required=True,
                help="length of the second short side")
args = vars(ap.parse_args())

hypotenuse = math.sqrt(math.pow(args["angle1"], 2) + math.pow(args["angle2"], 2))
print(f"The hypotenuse is {hypotenuse}")
