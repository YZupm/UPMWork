import sys

import our_fisica
import our_gui
import our_math_test


def main():
    our_fisica.ejecutar()
    our_math_test.main()
    sys.stdout.flush()
    our_gui.launch_dashboard()


if __name__ == "__main__":
    main()
