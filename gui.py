
def ask_parameters():
    """Ask for N, t1, t2 and the boundary condition, then return them.

    N must be a whole number from 10 to 100 (the box starts at 20).
    t1 must be from 0.0 to 2.0, and t2 from above 0.0 up to 2.0 (t1/t2 needs t2 > 0).
    The boundary condition must be "obc" or "pbc".
    """
    app = QApplication.instance() or QApplication([])
    chosen = {}

    window = QWidget()
    window.setObjectName("root")
    window.setWindowTitle("SSH chain")
    window.setStyleSheet("""
        QWidget#root { background: #16181d; }
        QFrame#header { background: #1F6AA5; }
        QLabel#title { color: white; font-size: 26px; font-weight: 700; }
        QLabel#subtitle { color: #D6E9F8; font-size: 13px; }
        QFrame#card { background: #22262e; border-radius: 16px; }
        QLabel[role="field"] { color: white; font-size: 14px; font-weight: 700; }
        QLabel[role="hint"] { color: #8B9BB4; font-size: 12px; }
        QLineEdit {
            background: #2b303b; color: white; border: 1px solid #3a4150;
            border-radius: 8px; padding: 8px 10px; font-size: 14px;
        }
        QLineEdit:focus { border: 1px solid #1F6AA5; }
        QPushButton[segment="true"] {
            background: #2b303b; color: #c5d0e0; border: none;
            border-radius: 8px; padding: 8px; font-size: 14px;
        }
        QPushButton[segment="true"]:checked { background: #1F6AA5; color: white; }
        QLabel#error { color: #FF6B6B; font-size: 13px; }
        QPushButton#run {
            background: #1F6AA5; color: white; border: none;
            border-radius: 10px; padding: 12px; font-size: 15px; font-weight: 700;
        }
        QPushButton#run:hover { background: #18588A; }
    """)

    root = QVBoxLayout(window)
    root.setContentsMargins(0, 0, 0, 0)
    root.setSpacing(0)

    header = QFrame()
    header.setObjectName("header")
    header.setFixedHeight(96)
    header_layout = QVBoxLayout(header)
    header_layout.setContentsMargins(28, 20, 28, 12)
    title = QLabel("SSH chain")
    title.setObjectName("title")
    subtitle = QLabel("Checks print in the terminal, then the plots open")
    subtitle.setObjectName("subtitle")
    header_layout.addWidget(title)
    header_layout.addWidget(subtitle)
    root.addWidget(header)

    card_wrap = QVBoxLayout()
    card_wrap.setContentsMargins(18, 18, 18, 18)
    card = QFrame()
    card.setObjectName("card")
    card_layout = QVBoxLayout(card)
    card_layout.setContentsMargins(22, 8, 22, 18)
    card_layout.setSpacing(0)
    card_wrap.addWidget(card)
    root.addLayout(card_wrap)

    def add_field(title_text, hint, default):
        label = QLabel(title_text)
        label.setProperty("role", "field")
        entry = QLineEdit(default)
        note = QLabel(hint)
        note.setProperty("role", "hint")
        card_layout.addSpacing(14)
        card_layout.addWidget(label)
        card_layout.addSpacing(6)
        card_layout.addWidget(entry)
        card_layout.addSpacing(3)
        card_layout.addWidget(note)
        return entry

    n_entry = add_field("Unit cells   N", "Whole number from 10 to 100", "20")
    t1_entry = add_field("Intracell hopping   t\u2081", "Number from 0.0 to 2.0", "0.4")
    t2_entry = add_field("Intercell hopping   t\u2082", "Number above 0.0, up to 2.0", "1.0")

    boundary_label = QLabel("Boundary condition")
    boundary_label.setProperty("role", "field")
    card_layout.addSpacing(14)
    card_layout.addWidget(boundary_label)
    card_layout.addSpacing(6)

    segment = QHBoxLayout()
    segment.setSpacing(8)
    boundary_group = QButtonGroup(window)
    boundary_group.setExclusive(True)
    for value in ("obc", "pbc"):
        button = QPushButton(value)
        button.setCheckable(True)
        button.setProperty("segment", True)
        button.setChecked(value == "obc")
        boundary_group.addButton(button)
        segment.addWidget(button)
    card_layout.addLayout(segment)
    card_layout.addSpacing(3)
    boundary_hint = QLabel("obc   open ends          pbc   periodic ring")
    boundary_hint.setProperty("role", "hint")
    card_layout.addWidget(boundary_hint)

    message = QLabel("")
    message.setObjectName("error")
    message.setWordWrap(True)
    message.setMinimumHeight(32)
    card_layout.addSpacing(8)
    card_layout.addWidget(message)

    def submit():
        message.setText("")
        try:
            N = float(n_entry.text().strip())
            if not N.is_integer():
                raise ValueError
            N = int(N)
        except ValueError:
            message.setText("N must be a whole number from 10 to 100.")
            return
        if not 10 <= N <= 100:
            message.setText("N must be from 10 to 100.")
            return

        try:
            t1 = float(t1_entry.text().strip())
        except ValueError:
            message.setText("t\u2081 must be a number from 0.0 to 2.0.")
            return
        if not 0.0 <= t1 <= 2.0:
            message.setText("t\u2081 must be from 0.0 to 2.0.")
            return

        try:
            t2 = float(t2_entry.text().strip())
        except ValueError:
            message.setText("t\u2082 must be a number above 0.0, up to 2.0.")
            return
        if not 0.0 < t2 <= 2.0:
            message.setText("t\u2082 must be above 0.0 and at most 2.0.")
            return

        checked = boundary_group.checkedButton()
        boundary_condition = checked.text().strip().lower() if checked else ""
        if boundary_condition not in ("obc", "pbc"):
            message.setText('Boundary condition must be "obc" or "pbc".')
            return

        chosen["values"] = (N, t1, t2, boundary_condition)
        window.close()

    run = QPushButton("Run checks and plot")
    run.setObjectName("run")
    run.clicked.connect(submit)
    card_layout.addSpacing(4)
    card_layout.addWidget(run)

    for entry in (n_entry, t1_entry, t2_entry):
        entry.returnPressed.connect(submit)
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
        QShortcut(QKeySequence(key), window).activated.connect(submit)

    window.setFixedWidth(440)
    window.adjustSize()
    window.setFixedSize(window.size())
    screen = app.primaryScreen().availableGeometry()
    frame = window.frameGeometry()
    frame.moveCenter(screen.center())
    window.move(frame.topLeft())
    window.show()
    app.exec()

    if "values" not in chosen:
        raise SystemExit
    return chosen["values"]

def print_summary(N, t1, t2, boundary_condition):

    def yn(flag):
        return "yes" if flag else "no"

    def show(title, headers, rows):
        print(f"\n{title}", flush=True)
        rows = [tuple(row) for row in rows]
        widths = [max(len(str(cell)) for cell in col) for col in zip(*([headers] + rows))]
        line = lambda row: "  ".join(str(cell).ljust(w) for cell, w in zip(row, widths))
        print(line(headers), flush=True)
        print("  ".join("-" * w for w in widths), flush=True)
        for row in rows:
            print(line(row), flush=True)

    print("\nSSH summary", flush=True)
    print(f"N = {N},  t1 = {t1:g},  t2 = {t2:g},  boundary = {boundary_condition}", flush=True)
    if not 0 < t1 < t2:
        print("Edge-state plots skipped: t1 is not between 0 and t2.", flush=True)


# ---------- Parameters from the user interface ----------
N, t1, t2, boundary_condition = ask_parameters()
print_summary(N, t1, t2, boundary_condition)
topological = 0 < t1 < t2                 # edge-state plots only make sense here

ratios = np.linspace(0, 2, 500)            # t1/t2 values for the sweeps (brief: t from 0.0 to 2.0)

H = Hamiltonian(N, t1, t2, boundary_condition)
E, psi = eigenvalue_solver(H)
sites = np.arange(1, 2*N + 1)
