"""Entry point: `ros2 run tomato_exp_ui tomato_exp_ui` or `tomato-exp-ui`."""
import sys

from PyQt5.QtWidgets import QApplication

from tomato_exp_ui.app import MainWindow


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
