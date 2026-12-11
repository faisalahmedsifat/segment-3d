"""Desktop application entry point for Segment3D."""

import sys

from PyQt5.QtWidgets import QApplication

from frame.file_selector import FileSelector


def main() -> int:
    """Launch the Segment3D STL file selector and 3D segmentation UI."""
    app = QApplication(sys.argv)
    window = FileSelector()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
