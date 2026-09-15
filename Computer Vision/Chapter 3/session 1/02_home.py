# USAGE
# python 02_home.py --angle1 3 --angle2 4
import math
import argparse
while True:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n1", "--angle1", required=True,
                    help="Enter the first-angle")
    ap.add_argument("-n2", "--angle2", required=True,
                    help="Enter the second-angle")
    args = vars(ap.parse_args())
    try:
        print(f'The hypotenuse if {math.sqrt(math.pow(float(args["angle1"]),2)+ math.pow(float(args["angle2"]),2))}')
        break
    except Exception as e:
        print(f'{e} \nrequest type is int of float')
        continue

