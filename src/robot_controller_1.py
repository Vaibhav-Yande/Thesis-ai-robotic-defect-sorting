

# robot_controller.py
import socket
import threading
import time

CRI_CONNECT     = "CRISTART 1000 CMD Connect CRIEND"
CRI_DISCONNECT  = "CRISTART 1001 CMD Disconnect CRIEND"
CRI_ENABLE      = "CRISTART 1002 CMD Enable CRIEND"
CRI_DISABLE     = "CRISTART 1003 CMD Disable CRIEND"

class RobotController:
    def __init__(self, host: str = "192.168.3.11", port: int = 3920, timeout: float = 3.0, retries: int = 3):
        # joint state caches
        self.pos_joint_current = {"ax1": 0.0, "ax2": 0.0, "ax3": 0.0, "ax4": 0.0, "ax5": 0.0, "ax6": 0.0}
        self.pos_joint_target  = self.pos_joint_current.copy()

        # CRI strings used below
        self.CRI_ALIVEJOG      = "CRISTART 1000 ALIVEJOG 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 CRIEND"
        self.CRI_PROGRAM_LOAD  = "CRISTART 1004 CMD LoadProgram [ProgName] CRIEND"
        self.CRI_PROGRAM_START = "CRISTART 1005 CMD StartProgram CRIEND"

        # connect with basic retries
        self.sock = None
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(timeout)
                s.connect((host, port))
                self.sock = s
                print("✅ Connected to robotic arm")
                break
            except OSError as e:
                last_err = e
                print(f"⚠ Connect attempt {attempt}/{retries} failed: {e}")
                time.sleep(1.0 * attempt)
        if self.sock is None:
            raise ConnectionError(f"Could not connect to {host}:{port}") from last_err

        # start background threads
        threading.Thread(target=self.read_msg,  daemon=True).start()
        threading.Thread(target=self.keep_alive, daemon=True).start()

    # ----------------- I/O -----------------
    def send_msg(self, msg: str, interval: float = 0.1, console: bool = True):
        """
        Send a CRI message. If console=False, we still send; we just skip printing.
        """
        if not self.sock:
            raise RuntimeError("Socket not connected.")
        if console:
            print(f"[Robot >>] {msg}")
        self.sock.sendall(msg.encode("utf-8"))
        time.sleep(interval)

    def read_msg(self):
        while True:
            try:
                data = self.sock.recv(1024)
                if not data:
                    print("[Robot] Connection closed by peer.")
                    break
                response = data.decode("utf-8", errors="ignore")
                # print(f"[Robot <<] {response.strip()}")
                self.update_current_joint_position(response)
            except Exception as e:
                print("Error reading:", e)
                break

    def keep_alive(self):
        while True:
            try:
                self.send_msg(self.CRI_ALIVEJOG, interval=0.0, console=False)
                time.sleep(0.5)
            except Exception as e:
                print("keep_alive error:", e)
                break

    # ------------- CRI helpers -------------
    def cmd_move_joint(self, ax1=0, ax2=0, ax3=0, ax4=0, ax5=0, ax6=0, speed=70.0) -> str:
        return f"CRISTART 2000 CMD Move Joint {ax1} {ax2} {ax3} {ax4} {ax5} {ax6} 0.0 0.0 0.0 {speed} CRIEND"

    def run_gripper_program(self, prog_name: str):
        self.send_msg(self.CRI_PROGRAM_LOAD.replace("[ProgName]", prog_name), console=True)
        self.send_msg(self.CRI_PROGRAM_START, console=True)
        time.sleep(1)

    # --------- joint state helpers ---------
    def update_current_joint_position(self, msg: str):
        data = msg.split()
        if "POSJOINTCURRENT" in data:
            idx = data.index("POSJOINTCURRENT")
            for i, key in enumerate(["ax1", "ax2", "ax3", "ax4", "ax5", "ax6"], 1):
                try:
                    self.pos_joint_current[key] = float(data[idx + i])
                except Exception:
                    pass

    def equals(self, target: dict) -> bool:
        return all(abs(self.pos_joint_current[k] - v) < 0.1 for k, v in target.items())

    def move_to_position(self, joint_dict: dict):
        self.pos_joint_target = joint_dict
        self.send_msg(self.cmd_move_joint(**joint_dict), console=True)
        while not self.equals(joint_dict):
            time.sleep(0.1)

    # ------------------ Task Definitions ------------------
    def run_task_1(self):
        print("▶ Running Task 1")
        self.run_gripper_program("GripperOpen.xml")
        self.move_to_position({"ax1": 0, "ax2": 0,   "ax3": 90,   "ax4": 0,   "ax5": 90,   "ax6": 0})
        self.move_to_position({"ax1": 0, "ax2": 7.0, "ax3": 108.5,"ax4": 0,   "ax5": 65.1, "ax6": 0})
        self.move_to_position({"ax1": 0, "ax2": 12.1,"ax3": 111.4,"ax4": -0.1,"ax5": 57.1,"ax6": 0.1})
        self.run_gripper_program("GripperClose.xml")
        self.move_to_position({"ax1": 0, "ax2": 0,   "ax3": 90,   "ax4": 0,   "ax5": 90,   "ax6": 0})
        self.move_to_position({"ax1": 90,"ax2": -9.2,"ax3": 108.5,"ax4": 0,   "ax5": 80.3,   "ax6": 0})
        self.run_gripper_program("GripperOpen.xml")
        self.move_to_position({"ax1": 0, "ax2": 0,   "ax3": 90,   "ax4": 0,   "ax5": 90,   "ax6": 0})

    def run_task_2(self):
        print("▶ Running Task 2")
        self.run_gripper_program("GripperOpen.xml")
        self.move_to_position({"ax1": 0,  "ax2": 0,   "ax3": 90,   "ax4": 0,   "ax5": 90,   "ax6": 0})
        self.move_to_position({"ax1": 0,  "ax2": 7.0, "ax3": 108.5,"ax4": 0,   "ax5": 65.1, "ax6": 0})
        self.move_to_position({"ax1": 0,  "ax2": 12.1,"ax3": 111.4,"ax4": -0.1,"ax5": 57.1,"ax6": 0.1})
        self.run_gripper_program("GripperClose.xml")
        self.move_to_position({"ax1": 0,  "ax2": 0,   "ax3": 90,   "ax4": 0,   "ax5": 90,   "ax6": 0})
        self.move_to_position({"ax1": -90.4, "ax2": -8.1, "ax3": 109.8, "ax4": 0, "ax5": 74.9, "ax6": 0})
        self.move_to_position({"ax1": -90.4, "ax2": 3.2, "ax3": 121.4, "ax4": 0, "ax5": 52.1, "ax6": 0})
        self.run_gripper_program("GripperOpen.xml")
        self.move_to_position({"ax1": 0,  "ax2": 0,   "ax3": 90,   "ax4": 0,   "ax5": 90, "ax6": 0})