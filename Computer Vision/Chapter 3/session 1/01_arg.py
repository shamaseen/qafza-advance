# USAGE
# python 01_arg.py --number1 10 --number2 34

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("-n1", "--number1", required=True,
 	help="number 1")
ap.add_argument("-n2", "--number2", required=True,
 	help="number 2")

args = vars(ap.parse_args())
print(args)
sum_ = int(args["number1"])+ int(args["number2"])
print("The sum for {} and {} is {}".format(args["number1"] ,args["number2"], sum_))
