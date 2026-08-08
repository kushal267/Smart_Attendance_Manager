import os
import sys
import shutil
import sqlite3
import time
import pickle
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
from fpdf import FPDF
import tensorflow as tf
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
import tkinter as tk
from tkinter import *
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk

import warnings
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['ABSL_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore', category=FutureWarning)
logging.getLogger('tensorflow').setLevel(logging.FATAL)
logging.getLogger('absl').setLevel(logging.FATAL)
from deepface import DeepFace

from password_manager import *
def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)
# Folder Architecture
USER_DOCS = os.path.join(os.path.expanduser('~'), 'Documents', 'Smart_Attendance_Manager')
DB_DIR = os.path.join(USER_DOCS, "Database")
DATASET_DIR = os.path.join(USER_DOCS, "Dataset")
REPORTS_DIR = os.path.join(USER_DOCS, "Attendance_Reports")

os.makedirs(DB_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "face_db.db")
MODEL_PATH = os.path.join(DB_DIR, "face_model.pkl")

# Haar Cascades
HAAR_FACE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
if not os.path.exists(HAAR_FACE): HAAR_FACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "haarcascade_frontalface_default.xml")

HAAR_EYE = cv2.data.haarcascades + "haarcascade_eye.xml"
if not os.path.exists(HAAR_EYE): HAAR_EYE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "haarcascade_eye.xml")

def enhance_image(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced_bgr = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    gaussian_blur = cv2.GaussianBlur(enhanced_bgr, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced_bgr, 1.5, gaussian_blur, -0.5, 0)
    return sharpened

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS admin(id INTEGER PRIMARY KEY, password TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS users(user_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, dataset_path TEXT, reg_date TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS attendance(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, name TEXT, date TEXT, in_time TEXT, out_time TEXT, FOREIGN KEY(user_id) REFERENCES users(user_id))")
    cur.execute("CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, report_email TEXT, app_password TEXT)")
    if cur.execute("SELECT COUNT(*) FROM settings").fetchone()[0] == 0:
        cur.execute("INSERT INTO settings (report_email, app_password) VALUES ('', '')")
    conn.commit()
    conn.close()

init_db()


class FaceAttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Attendance Manager")
        self.root.geometry("1200x700")
        self.root.state('zoomed')
        self.root.minsize(950, 600)  
        self.root.configure(bg="#F4F6F9")
        self.root.resizable(True, True)
        try:
            self.root.iconbitmap(resource_path("icon.ico"))
        except Exception:
            pass
        self.cam = None
        self.stats_timer = None
        self.scan_timer = None
        self.reg_timer = None
        self.is_capturing = False
        self.email_sent_today = False

        self.face_cascade = cv2.CascadeClassifier(HAAR_FACE)
        self.eye_cascade = cv2.CascadeClassifier(HAAR_EYE)
        
        self.known_embeddings = []
        self.known_ids = []
        self.known_names = []

        self.container = Frame(self.root, bg="#F4F6F9")
        self.container.pack(fill="both", expand=True)
        try:
            self.root.iconbitmap(resource_path("icon.ico"))
        except Exception:
            pass
        self.cam = None 
        
        try:
            self.original_bg = Image.open(resource_path("bg_image.jpg"))
        except Exception:
            self.original_bg = None

        try:
            self.internal_bg_original = Image.open(resource_path("internal_bg.jpg"))
        except Exception:
            self.internal_bg_original = None

        if self.is_first_time_setup():
            self.show_initial_setup_screen()
        else:
            self.show_main_menu()
            self.check_auto_email_trigger()

    def is_first_time_setup(self):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        count = cur.execute("SELECT COUNT(*) FROM admin").fetchone()[0]
        conn.close()
        return count == 0


    # INITIAL SCREENS

    def show_initial_setup_screen(self):
        for widget in self.container.winfo_children(): widget.destroy()

        self.canvas = tk.Canvas(self.container, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        try:
            bg_img = self.original_bg.resize((1200, 700), Image.LANCZOS)
            self.bg_photo = ImageTk.PhotoImage(bg_img)
            self.bg_id = self.canvas.create_image(600, 350, image=self.bg_photo, anchor="center")
        except Exception:
            self.canvas.configure(bg="#F4F6F9")
            self.bg_id = self.canvas.create_image(600, 350, image="", anchor="center")

        self.header_id = self.canvas.create_text(600, 80, text="SMART ATTENDANCE MANAGER", font=("Segoe UI", 26, "bold"), fill="#2C3E50", anchor="center")
        self.title_id = self.canvas.create_text(600, 250, text="INITIAL SYSTEM SETUP", font=("Segoe UI", 32, "bold"), fill="#2C3E50", anchor="center")
        self.sub_id = self.canvas.create_text(600, 310, text="Welcome! Please create a Master Admin Password\nto secure your database and records.", font=("Segoe UI", 14), fill="#34495E", anchor="center", justify="center")

        pwd_entry = Entry(self.container, font=("Segoe UI", 18), show="*", width=20, bg="#FFFFFF", fg="#000000", relief="solid", bd=1, justify="center")
        self.entry_id = self.canvas.create_window(600, 380, window=pwd_entry, anchor="center")
        pwd_entry.focus_set()

        def save_and_start():
            pwd = pwd_entry.get().strip()
            if not pwd:
                messagebox.showerror("Error", "Password cannot be empty!")
                return
            setup_password(pwd)
            messagebox.showinfo("Success", f"System Secured Successfully!\nYour data will be saved in:\n{USER_DOCS}")
            self.root.unbind("<Return>")
            self.show_main_menu()
            self.check_auto_email_trigger()

        start_btn = Button(self.container, text="SAVE AND START SYSTEM", font=("Segoe UI", 14, "bold"), bg="#27AE60", fg="white", width=25, height=2, relief="flat", cursor="hand2", command=save_and_start)
        self.btn_id = self.canvas.create_window(600, 460, window=start_btn, anchor="center")

        self.root.bind("<Return>", lambda e: save_and_start())

        def on_resize(event):
            if event.widget == self.canvas:
                w, h = event.width, event.height
                if hasattr(self, 'original_bg') and self.original_bg:
                    resized_bg = self.original_bg.resize((w, h), Image.LANCZOS)
                    self.bg_photo = ImageTk.PhotoImage(resized_bg)
                    self.canvas.itemconfig(self.bg_id, image=self.bg_photo)
                
                self.canvas.coords(self.bg_id, w/2, h/2)
                self.canvas.coords(self.header_id, w/2, 80)
                self.canvas.coords(self.title_id, w/2, h/2 - 100)
                self.canvas.coords(self.sub_id, w/2, h/2 - 40)
                self.canvas.coords(self.entry_id, w/2, h/2 + 30)
                self.canvas.coords(self.btn_id, w/2, h/2 + 110)

        self.canvas.bind("<Configure>", on_resize)

    def clear_container(self):
        self.stop_all_processes()
        for widget in self.container.winfo_children(): widget.destroy()

    def stop_all_processes(self):
        if self.cam:
            self.cam.release()
            self.cam = None
        self.is_capturing = False
        if self.stats_timer: self.root.after_cancel(self.stats_timer); self.stats_timer = None
        if self.scan_timer: self.root.after_cancel(self.scan_timer); self.scan_timer = None
        if self.reg_timer: self.root.after_cancel(self.reg_timer); self.reg_timer = None

    def show_main_menu(self):
        self.clear_container()
        
        self.canvas = tk.Canvas(self.container, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        try:
            bg_img = self.original_bg.resize((1200, 700), Image.LANCZOS)
            self.bg_photo = ImageTk.PhotoImage(bg_img)
            self.bg_id = self.canvas.create_image(600, 350, image=self.bg_photo, anchor="center")
        except Exception:
            self.canvas.configure(bg="#F4F6F9")
            self.bg_id = self.canvas.create_image(600, 350, image="", anchor="center")

        self.header_id = self.canvas.create_text(600, 80, text="SMART ATTENDANCE MANAGER", font=("Segoe UI", 26, "bold"), fill="#2C3E50", anchor="center")

        self.admin_title = self.canvas.create_text(350, 300, text="ADMIN PANEL", font=("Segoe UI", 26, "bold"), fill="#2C3E50", anchor="center")
        self.admin_sub = self.canvas.create_text(350, 360, text="System Configuration\n& Records Management", font=("Segoe UI", 14), fill="#34495E", anchor="center", justify="center")
        admin_btn = Button(self.container, text="LOGIN AS ADMIN", font=("Segoe UI", 14, "bold"), bg="#3498DB", fg="white", width=20, height=2, relief="flat", cursor="hand2", command=self.handle_admin_login)
        self.admin_btn_id = self.canvas.create_window(350, 440, window=admin_btn, anchor="center")

        self.user_title = self.canvas.create_text(850, 300, text="USER PANEL", font=("Segoe UI", 26, "bold"), fill="#2C3E50", anchor="center")
        self.user_sub = self.canvas.create_text(850, 360, text="Secure Biometric Check-In\n& Check-Out Terminal", font=("Segoe UI", 14), fill="#34495E", anchor="center", justify="center")
        user_btn = Button(self.container, text="OPEN SCANNER", font=("Segoe UI", 14, "bold"), bg="#27AE60", fg="white", width=20, height=2, relief="flat", cursor="hand2", command=self.show_user_panel)
        self.user_btn_id = self.canvas.create_window(850, 440, window=user_btn, anchor="center")

        def on_resize(event):
            if event.widget == self.canvas:
                w, h = event.width, event.height
                if hasattr(self, 'original_bg') and self.original_bg:
                    resized_bg = self.original_bg.resize((w, h), Image.LANCZOS)
                    self.bg_photo = ImageTk.PhotoImage(resized_bg)
                    self.canvas.itemconfig(self.bg_id, image=self.bg_photo)

                self.canvas.coords(self.bg_id, w/2, h/2)
                self.canvas.coords(self.header_id, w/2, 80)
                self.canvas.coords(self.admin_title, w*0.30, h/2 - 50)
                self.canvas.coords(self.admin_sub, w*0.30, h/2 + 10)
                self.canvas.coords(self.admin_btn_id, w*0.30, h/2 + 90)
                self.canvas.coords(self.user_title, w*0.70, h/2 - 50)
                self.canvas.coords(self.user_sub, w*0.70, h/2 + 10)
                self.canvas.coords(self.user_btn_id, w*0.70, h/2 + 90)

        self.canvas.bind("<Configure>", on_resize)

    def handle_admin_login(self):
        pwd = simpledialog.askstring("Admin Login", "Enter Admin Password:", show="*")
        if pwd and verify_password(pwd):
            self.show_admin_panel()
        elif pwd:
            messagebox.showerror("Error", "Wrong Password")

    
    # INTERNAL SCREENS (Admin & Scanner)
   
    def show_admin_panel(self):
        self.clear_container()
        header = Frame(self.container, bg="#1A252C", height=90)
        header.pack(fill="x")
        Label(header, text="ADMIN DASHBOARD", font=("Segoe UI", 24, "bold"), fg="white", bg="#1A252C").pack(pady=22)

        self.admin_left = Frame(self.container, bg="#22303C", width=280, highlightbackground="#38444D", highlightthickness=1)
        self.admin_left.pack(side="left", fill="y")
        self.admin_left.pack_propagate(False)

        self.admin_right = Frame(self.container, bg="#15202B")
        self.admin_right.pack(side="left", fill="both", expand=True)

       
        if hasattr(self, 'internal_bg_original') and self.internal_bg_original:
            self.admin_bg_lbl = Label(self.admin_right, bg="#15202B")
            self.admin_bg_lbl.place(x=0, y=0, relwidth=1, relheight=1)
            
            def resize_admin_bg(event):
                if event.widget == self.admin_right:
                    w, h = event.width, event.height
                    if w > 10 and h > 10:
                        res = self.internal_bg_original.resize((w, h), Image.LANCZOS)
                        self.admin_bg_photo = ImageTk.PhotoImage(res)
                        if hasattr(self, 'admin_bg_lbl') and self.admin_bg_lbl.winfo_exists():
                            self.admin_bg_lbl.config(image=self.admin_bg_photo)
            
            self.admin_right.bind("<Configure>", resize_admin_bg)

        self.build_admin_menu()
        self.show_admin_dashboard_home()

    def build_admin_menu(self):
        Label(self.admin_left, text="MENU", font=("Segoe UI", 16, "bold"), bg="#22303C", fg="#8899A6").pack(pady=(15,10))
        btn_container = Frame(self.admin_left, bg="#22303C")
        btn_container.pack(fill="both", expand=True, padx=15, pady=10)
        buttons = [
            ("Dashboard Home", self.show_admin_dashboard_home, "#34495E"), 
            ("Register Face", self.show_admin_register, "#27AE60"), 
            ("View Users", self.show_admin_users, "#2980B9"), 
            ("Delete User", self.admin_delete_user, "#E74C3C"), 
            ("Check Attendance", self.show_admin_attendance, "#3498DB"), 
            ("Export Attendance", self.admin_export, "#F39C12"), 
            ("⚙️ Email Settings", self.show_settings_panel, "#8E44AD"), 
            ("Reset Attendance", self.admin_reset_att, "#D35400"), 
            ("Reset Password", self.admin_reset_pass, "#95A5A6"), 
            ("Logout to Home", self.show_main_menu, "#C0392B") 
        ]

        for text, cmd, bg_col in buttons:
            Button(btn_container, text=text, command=cmd, bg=bg_col, fg="white", font=("Segoe UI", 11, "bold"), relief="flat", cursor="hand2").pack(fill="x", expand=True, pady=3)

    def clear_admin_right(self):
        self.stop_all_processes()
        for w in self.admin_right.winfo_children():
            if not (hasattr(self, 'admin_bg_lbl') and w == self.admin_bg_lbl):
                w.destroy()

    def show_admin_dashboard_home(self):
        self.clear_admin_right()
        
        content = Frame(self.admin_right, bg="#15202B")
        content.pack(expand=True)

        Label(content, text="Dashboard Overview", font=("Segoe UI", 28, "bold"), fg="white", bg="#15202B").pack(pady=(0, 20))
        
        stats_frame = Frame(content, bg="#15202B")
        stats_frame.pack()

        box1 = Frame(stats_frame, bg="#22303C", width=220, height=140, highlightbackground="#3498DB", highlightthickness=2)
        box1.grid(row=0, column=0, padx=30)
        box1.pack_propagate(False)
        Label(box1, text="Total Students", font=("Segoe UI", 14, "bold"), fg="#8899A6", bg="#22303C").pack(pady=(20, 5))
        self.lbl_total_users = Label(box1, text="0", font=("Segoe UI", 32, "bold"), fg="#3498DB", bg="#22303C")
        self.lbl_total_users.pack()

        box2 = Frame(stats_frame, bg="#22303C", width=220, height=140, highlightbackground="#27AE60", highlightthickness=2)
        box2.grid(row=0, column=1, padx=30)
        box2.pack_propagate(False)
        Label(box2, text="Present Today", font=("Segoe UI", 14, "bold"), fg="#8899A6", bg="#22303C").pack(pady=(20, 5))
        self.lbl_today_att = Label(box2, text="0", font=("Segoe UI", 32, "bold"), fg="#27AE60", bg="#22303C")
        self.lbl_today_att.pack()
        self.update_admin_stats()

    def update_admin_stats(self):
        if not hasattr(self, 'lbl_total_users') or not self.lbl_total_users.winfo_exists(): return
        try:
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            self.lbl_total_users.config(text=str(cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]))
            today = datetime.now().strftime("%d-%m-%Y")
            self.lbl_today_att.config(text=str(cur.execute("SELECT COUNT(*) FROM attendance WHERE date=?", (today,)).fetchone()[0]))
            conn.close()
        except Exception: pass
        self.stats_timer = self.root.after(5000, self.update_admin_stats)

    def show_admin_users(self):
        self.clear_admin_right()
        
        content = Frame(self.admin_right, bg="#15202B")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        Label(content, text="Registered Users", font=("Segoe UI", 24, "bold"), fg="white", bg="#15202B").pack(pady=(10, 10))
        self._create_table(content, ("USER ID", "NAME", "REG. DATE"), "SELECT user_id, name, reg_date FROM users")

    def show_admin_attendance(self):
        self.clear_admin_right()
        
        content = Frame(self.admin_right, bg="#15202B")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        Label(content, text="Attendance Records", font=("Segoe UI", 24, "bold"), fg="white", bg="#15202B").pack(pady=(10, 10))
        query = """
            SELECT user_id, name, date, in_time, out_time, 
            CASE 
                WHEN out_time = 'Pending' THEN '-'
                ELSE 'Present'
            END as status 
            FROM attendance
        """
        self._create_table(content, ("USER ID", "NAME", "DATE", "CHECK-IN TIME", "CHECK-OUT TIME", "STATUS"), query)

    def _create_table(self, parent, columns, query):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview.Heading", font=("Segoe UI", 12, "bold"), background="#1A252C", foreground="white")
        style.configure("Treeview", font=("Segoe UI", 11), rowheight=30, background="#22303C", foreground="white", fieldbackground="#22303C")
        style.map('Treeview', background=[('selected', '#3498DB')])
        
        tree_frame = Frame(parent, bg="#15202B")
        tree_frame.pack(fill="both", expand=True, padx=20, pady=10)
        tree = ttk.Treeview(tree_frame, columns=columns, show="headings")
        for col in columns: tree.heading(col, text=col)
        tree.pack(fill="both", expand=True)

        conn = sqlite3.connect(DB_PATH)
        for row in conn.cursor().execute(query).fetchall(): tree.insert("", END, values=row)
        conn.close()

    def show_settings_panel(self):
        self.clear_admin_right()
        
        content = Frame(self.admin_right, bg="#15202B")
        content.pack(expand=True)

        Label(content, text="⚙️ Email Automation Settings", font=("Segoe UI", 24, "bold"), fg="white", bg="#15202B").pack(pady=(0, 20))
        
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        settings = cur.execute("SELECT report_email, app_password FROM settings WHERE id=1").fetchone()
        conn.close()

        frame = Frame(content, bg="#22303C", highlightbackground="#38444D", highlightthickness=2, padx=40, pady=40)
        frame.pack()

        Label(frame, text="Report Email ID:", font=("Segoe UI", 14), bg="#22303C", fg="white").grid(row=0, column=0, sticky="w", pady=15)
        em_ent = Entry(frame, font=("Segoe UI", 14), width=25, bg="#15202B", fg="white", relief="solid", bd=1, insertbackground="white")
        em_ent.grid(row=0, column=1, pady=15, padx=20)
        em_ent.insert(0, settings[0])

        Label(frame, text="Google App Password:", font=("Segoe UI", 14), bg="#22303C", fg="white").grid(row=1, column=0, sticky="w", pady=15)
        pass_ent = Entry(frame, font=("Segoe UI", 14), width=25, bg="#15202B", fg="white", show="*", relief="solid", bd=1, insertbackground="white")
        pass_ent.grid(row=1, column=1, pady=15, padx=20)
        pass_ent.insert(0, settings[1])

        Label(frame, text="(Leave blank if you don't want auto-emails)", font=("Segoe UI", 10, "italic"), fg="#8899A6", bg="#22303C").grid(row=2, column=0, columnspan=2, pady=(0, 20))

        def save_settings():
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("UPDATE settings SET report_email=?, app_password=? WHERE id=1", (em_ent.get(), pass_ent.get()))
            conn.commit()
            conn.close()
            messagebox.showinfo("Success", "Email Settings Updated Successfully!")

        Button(frame, text="SAVE SETTINGS", font=("Segoe UI", 14, "bold"), bg="#27AE60", fg="white", cursor="hand2", relief="flat", width=20, command=save_settings).grid(row=3, column=0, columnspan=2, pady=(10,0))

    def train_model_internal(self):
        try:
            if not os.path.exists(DATASET_DIR):
                if os.path.exists(MODEL_PATH): os.remove(MODEL_PATH)
                return

            known_emb, known_ids, known_names = [], [], []
            if os.path.exists(MODEL_PATH):
                with open(MODEL_PATH, "rb") as f:
                    known_emb, known_ids, known_names = pickle.load(f)

            persons = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
            if not persons:
                if os.path.exists(MODEL_PATH): os.remove(MODEL_PATH)
                return

            valid_ids = []
            folder_dict = {}
            for person in persons:
                if "_" in person and person.split("_", 1)[0].isdigit():
                    u_id = int(person.split("_", 1)[0])
                    folder_dict[u_id] = person
                    valid_ids.append(u_id)

            upd_emb, upd_ids, upd_names = [], [], []
            for emb, u_id, u_name in zip(known_emb, known_ids, known_names):
                if u_id in valid_ids:
                    upd_emb.append(emb)
                    upd_ids.append(u_id)
                    upd_names.append(u_name)
            
            known_emb, known_ids, known_names = upd_emb, upd_ids, upd_names

            existing_ids = set(known_ids)
            for u_id in valid_ids:
                if u_id not in existing_ids:
                    person_dir = folder_dict[u_id]
                    person_path = os.path.join(DATASET_DIR, person_dir)
                    user_name = person_dir.split("_", 1)[1]
                    for image_name in os.listdir(person_path):
                        img_path = os.path.join(person_path, image_name)
                        img = cv2.imread(img_path)
                        if img is None: continue
                        try:
                            reps = DeepFace.represent(img_path=img, model_name="Facenet", detector_backend="retinaface", enforce_detection=False, align=False)
                            if reps:
                                known_emb.append(reps[0]["embedding"])
                                known_ids.append(u_id)
                                known_names.append(user_name)
                        except Exception: continue

            if known_emb:
                with open(MODEL_PATH, "wb") as f:
                    pickle.dump((known_emb, known_ids, known_names), f)
            else:
                if os.path.exists(MODEL_PATH): os.remove(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Training Error", f"Failed to train model:\n{str(e)}")

    
    # REGISTRATION PANEL 
    def show_admin_register(self):
        self.clear_admin_right()
        
        content = Frame(self.admin_right, bg="#22303C", highlightbackground="#3498DB", highlightthickness=2, padx=30, pady=10)
        content.pack(expand=True)

        Label(content, text="Register New Student", font=("Segoe UI", 24, "bold"), fg="white", bg="#22303C").pack(pady=(0, 10))

        input_frame = Frame(content, bg="#22303C")
        input_frame.pack(pady=5)
        Label(input_frame, text="Student Name :", font=("Segoe UI", 14, "bold"), bg="#22303C", fg="white").grid(row=0, column=0, padx=5)
        self.name_entry = Entry(input_frame, font=("Segoe UI", 14), width=20, relief="solid", bd=1, bg="#15202B", fg="white", insertbackground="white")
        self.name_entry.grid(row=0, column=1, padx=5)

        self.start_btn = Button(input_frame, text="Start Camera", font=("Segoe UI", 12, "bold"), bg="#3498DB", fg="white", cursor="hand2", relief="flat", command=self.start_registration)
        self.start_btn.grid(row=0, column=2, padx=10)

        self.reg_status_lbl = Label(input_frame, text="Images: 0/50", font=("Segoe UI", 12, "bold"), bg="#22303C", fg="#F1C40F")
        self.reg_status_lbl.grid(row=0, column=3, padx=10)
        
        self.cam_frame = Frame(content, bg="black", highlightbackground="#38444D", highlightthickness=2)
        self.cam_frame.pack(pady=10)
       
        self.video_label = Label(self.cam_frame, bg="black", width=560, height=420)
        self.video_label.pack()

    def start_registration(self):
        name = self.name_entry.get().strip()
        if not name: return messagebox.showerror("Error", "Name cannot be empty.")

        self.reg_safe_name = name.replace(" ", "_")
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("INSERT INTO users(name, reg_date) VALUES(?,?)", (name, datetime.now().strftime("%d-%m-%Y")))
        self.reg_user_id = cur.lastrowid
        self.reg_path = os.path.join(DATASET_DIR, f"{self.reg_user_id}_{self.reg_safe_name}")
        os.makedirs(self.reg_path, exist_ok=True)
        cur.execute("UPDATE users SET dataset_path = ? WHERE user_id = ?", (self.reg_path, self.reg_user_id))
        conn.commit(); conn.close()

        self.start_btn.config(state=DISABLED)
        self.name_entry.config(state=DISABLED)
        self.cam = cv2.VideoCapture(0)
        self.reg_count = 0
        self.is_capturing = True
        self.process_registration()

    def process_registration(self):
        if not self.is_capturing or not self.cam or not hasattr(self, 'video_label') or not self.video_label.winfo_exists(): return
        ret, img = self.cam.read()
        if ret:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            display_img = img.copy()
            for (x, y, w, h) in faces:
                cv2.rectangle(display_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                face_crop = img[y:y+h, x:x+w]
                enhanced_face = enhance_image(face_crop)
                
                self.reg_count += 1
                cv2.imwrite(f"{self.reg_path}/{self.reg_count}.jpg", enhanced_face)
                
               
                self.reg_status_lbl.config(text=f"Images: {self.reg_count}/50")
                if self.reg_count >= 50: break

            cv2.putText(display_img, f"Captured: {self.reg_count}/50", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
         
            display_img = cv2.resize(display_img, (560, 420))
            img_tk = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)))
            self.video_label.img_tk = img_tk
            self.video_label.configure(image=img_tk)

            if self.reg_count >= 50:
                self.is_capturing = False
                self.cam.release()
                self.cam = None
                
                self.video_label.configure(image='', text="⚙️ Processing Face Data...\n\nTraining AI Model, Please Wait...", font=("Segoe UI", 18, "bold"), fg="#F1C40F", bg="#22303C", justify="center")
                self.root.update()
                
                self.train_model_internal() 
                
                messagebox.showinfo("Done", f"Registration Completed!\nStudent ID: {self.reg_user_id}\nAI Model Trained Successfully!")
                self.show_admin_dashboard_home()
                return

        self.reg_timer = self.root.after(100, self.process_registration)

    def admin_delete_user(self):
        u_id = simpledialog.askstring("Delete User", "Enter 'USER ID' to delete:")
        if not u_id: return
        try: user_id = int(u_id)
        except ValueError: return messagebox.showerror("Error", "Invalid numeric ID.")

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        row = cur.execute("SELECT name, dataset_path FROM users WHERE user_id=?", (user_id,)).fetchone()
        if not row: messagebox.showerror("Error", "ID not found."); conn.close(); return
        
        if messagebox.askyesno("Warning", f"Delete user '{row[0]}' (ID: {user_id})?"):
            if row[1] and os.path.exists(row[1]): shutil.rmtree(row[1])
            cur.execute("DELETE FROM users WHERE user_id=?", (user_id,))
            cur.execute("DELETE FROM attendance WHERE user_id=?", (user_id,))
            conn.commit(); conn.close()
            
            self.root.config(cursor="wait")
            self.root.update()
            self.train_model_internal() 
            self.root.config(cursor="")
            
            self.show_admin_dashboard_home()
            messagebox.showinfo("Done", "Deleted and Retrained.")
        else: conn.close()

    def admin_export(self):
        try:
            conn = sqlite3.connect(DB_PATH)
            dates_df = pd.read_sql_query("SELECT DISTINCT date FROM attendance", conn)
            
            if dates_df.empty:
                conn.close()
                return messagebox.showinfo("Info", "No attendance records found to export.")

            for date in dates_df['date']:
                query = f"""
                    SELECT u.user_id as 'User ID', u.name as 'Name',
                           '{date}' as 'Date',
                           COALESCE(a.in_time, '-') as 'Check-In Time',
                           COALESCE(a.out_time, '-') as 'Check-Out Time',
                           CASE
                               WHEN a.in_time IS NULL THEN 'Absent'
                               WHEN a.out_time = 'Pending' THEN '-'
                               ELSE 'Present'
                           END as 'Status'
                    FROM users u
                    LEFT JOIN attendance a ON u.user_id = a.user_id AND a.date = '{date}'
                """
                day_df = pd.read_sql_query(query, conn)
                filename = os.path.join(REPORTS_DIR, f"Attendance_Report_{date}.xlsx")
                day_df.to_excel(filename, index=False)
                
            conn.close()
            messagebox.showinfo("Success", f"Day-wise Excel Reports exported to:\n{REPORTS_DIR}")
        except Exception as e:
            messagebox.showerror("Error", f"Export failed: {e}")

    def admin_reset_att(self):
        if messagebox.askyesno("Confirm", "Delete All Attendance?"):
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("DELETE FROM attendance")
            cur.execute("DELETE FROM sqlite_sequence WHERE name='attendance'")
            conn.commit(); conn.close()
            self.show_admin_dashboard_home()
            messagebox.showinfo("Done", "Attendance Deleted")

    def admin_reset_pass(self):
        old = simpledialog.askstring("Password", "Enter Old Password", show="*")
        if old and verify_password(old):
            new = simpledialog.askstring("Password", "Enter New Password", show="*")
            if new: setup_password(new); messagebox.showinfo("Success", "Password Changed")
        elif old: messagebox.showerror("Error", "Wrong Password")

   
    # user pannel
    def show_user_panel(self):
        self.clear_container()
        header = Frame(self.container, bg="#1A252C", height=90)
        header.pack(fill="x")
        Label(header, text="ATTENDANCE SCANNER", font=("Segoe UI", 24, "bold"), fg="white", bg="#1A252C").pack(pady=22)

        self.scanner_container = Frame(self.container, bg="#15202B")
        self.scanner_container.pack(fill="both", expand=True)

        if hasattr(self, 'internal_bg_original') and self.internal_bg_original:
            self.scan_bg_lbl = Label(self.scanner_container, bg="#15202B")
            self.scan_bg_lbl.place(x=0, y=0, relwidth=1, relheight=1)
            
            def resize_scan_bg(event):
                if event.widget == self.scanner_container:
                    w, h = event.width, event.height
                    if w > 10 and h > 10:
                        res = self.internal_bg_original.resize((w, h), Image.LANCZOS)
                        self.scan_bg_photo = ImageTk.PhotoImage(res)
                        if hasattr(self, 'scan_bg_lbl') and self.scan_bg_lbl.winfo_exists():
                            self.scan_bg_lbl.config(image=self.scan_bg_photo)
            
            self.scanner_container.bind("<Configure>", resize_scan_bg)

     
        start_btn = Button(self.scanner_container, text="START SCANNER", font=("Segoe UI", 16, "bold"), bg="#27AE60", fg="white", width=25, height=2, cursor="hand2", relief="flat", command=self.start_scanner)
        start_btn.place(relx=0.5, rely=0.4, anchor="center")

        back_btn = Button(self.scanner_container, text="BACK TO HOME", font=("Segoe UI", 16, "bold"), bg="#7F8C8D", fg="white", width=25, height=2, cursor="hand2", relief="flat", command=self.show_main_menu)
        back_btn.place(relx=0.5, rely=0.6, anchor="center")  

    def load_recognizer(self):
        if not os.path.exists(MODEL_PATH): return False
        try:
            with open(MODEL_PATH, "rb") as f:
                self.known_embeddings, self.known_ids, self.known_names = pickle.load(f)
            return len(self.known_embeddings) > 0
        except Exception: return False

    def check_blink(self, gray_frame, bbox):
        if self.eye_cascade.empty(): return False
        x, y, w, h = bbox
        ry1, ry2, rx1, rx2 = y + int(h*0.25), y + int(h*0.50), x + int(w*0.15), x + int(w*0.85)
        if ry1<0 or ry2>gray_frame.shape[0] or rx1<0 or rx2>gray_frame.shape[1]: return False
        eyes = self.eye_cascade.detectMultiScale(gray_frame[ry1:ry2, rx1:rx2], 1.1, 7, minSize=(15,15))
        return len(eyes) == 0

    def find_best_match(self, face_img):
        try:
            reps = DeepFace.represent(img_path=face_img, model_name="Facenet", detector_backend="skip", enforce_detection=False, align=False)
            if not reps: return -1, "Unknown"
            
            target_emb = np.array(reps[0]["embedding"])
            best_dist = float("inf")
            best_idx = -1
            
            for i, emb in enumerate(self.known_embeddings):
                dist = np.linalg.norm(target_emb - np.array(emb))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
                    
            if best_dist < 10.0: 
                return self.known_ids[best_idx], self.known_names[best_idx]
            return -1, "Unknown"
        except Exception: return -1, "Unknown"

    def start_scanner(self):
        if not self.load_recognizer(): return messagebox.showerror("Error", "Model empty! Please register a face first.")
        
        for w in self.scanner_container.winfo_children():
            if not (hasattr(self, 'scan_bg_lbl') and w == self.scan_bg_lbl):
                w.destroy()

        content = Frame(self.scanner_container, bg="#22303C", highlightbackground="#3498DB", highlightthickness=2, padx=20, pady=10)
        content.pack(expand=True)

        self.preview_frame = Frame(content, bg="black", highlightbackground="#38444D", highlightthickness=2)
        self.preview_frame.pack(pady=5)
       
        self.video_label = Label(self.preview_frame, bg="black", width=560, height=420)
        self.video_label.pack()

        self.info_lbl = Label(content, text="Status: Starting...", font=("Segoe UI", 14, "bold"), fg="white", bg="#22303C")
        self.info_lbl.pack(pady=5)

       
        bf = Frame(content, bg="#22303C")
        bf.pack(pady=5)
        Button(bf, text="MANUAL MARK", font=("Segoe UI", 12, "bold"), bg="#E74C3C", fg="white", cursor="hand2", command=self.manual_mark, relief="flat", width=15).pack(side=LEFT, padx=10)
        Button(bf, text="CANCEL / STOP", font=("Segoe UI", 12, "bold"), bg="#7F8C8D", fg="white", cursor="hand2", command=self.show_user_panel, relief="flat", width=15).pack(side=LEFT, padx=10)

        self.last_bbox = None; self.last_name = "Unknown"; self.last_user_id = -1
        self.close_eye_start = None
        self.frame_count = 0
        self.cam = cv2.VideoCapture(0)
        self.process_scanner()

    def process_scanner(self):
        if not self.cam or not hasattr(self, 'video_label') or not self.video_label.winfo_exists(): return
        ret, img = self.cam.read()
        if not ret: self.show_user_panel(); return

        self.frame_count += 1
        display_img, gray = img.copy(), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if self.frame_count % 10 == 0: 
            faces = self.face_cascade.detectMultiScale(gray, 1.2, 5)
            if len(faces) > 0:
                self.last_bbox = max(faces, key=lambda i: i[2]*i[3])
                x, y, w, h = self.last_bbox
                face_rgb = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
                self.last_user_id, self.last_name = self.find_best_match(face_rgb)
            else: self.last_bbox, self.close_eye_start = None, None

        if self.last_bbox is not None:
            x, y, w, h = self.last_bbox
            color = (0, 255, 0) if self.last_name != "Unknown" else (0, 0, 255)
            cv2.rectangle(display_img, (x, y), (x+w, y+h), color, 2)
            cv2.putText(display_img, self.last_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            if self.last_name != "Unknown":
                if self.check_blink(gray, self.last_bbox):
                    if not self.close_eye_start: self.close_eye_start = time.time()
                    el = time.time() - self.close_eye_start
                    cv2.putText(display_img, f"Eyes Closed: {int(el)}s", (20, 40), 0, 0.8, (0, 255, 255), 2)
                    self.info_lbl.config(text=f"Eyes Closed: {int(el)}s", fg="#F1C40F")
                    if el >= 2.0: self.mark_attendance(); return
                else:
                    self.close_eye_start = None
                    self.info_lbl.config(text=f"Recognized: {self.last_name}. Close eyes to mark.", fg="#27AE60")
            else: self.info_lbl.config(text="Unknown Person", fg="#E74C3C")
        else: self.info_lbl.config(text="Looking for face...", fg="#8899A6")

      
        display_img = cv2.resize(display_img, (560, 420))
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)))
        self.video_label.img_tk = img_tk
        self.video_label.configure(image=img_tk)
        self.scan_timer = self.root.after(15, self.process_scanner)

    def manual_mark(self):
        if self.last_name != "Unknown": self.mark_attendance()
        else: messagebox.showwarning("Warning", "No known face detected!")

    def mark_attendance(self):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        dt = datetime.now().strftime('%d-%m-%Y')
        tm = datetime.now().strftime('%H:%M:%S')
        
        record = cur.execute('SELECT id, out_time FROM attendance WHERE user_id=? AND date=?', (self.last_user_id, dt)).fetchone()
        
        if record is None:
            cur.execute('INSERT INTO attendance(user_id, name, date, in_time, out_time) VALUES(?,?,?,?,?)', (self.last_user_id, self.last_name, dt, tm, "Pending"))
            messagebox.showinfo("Success", f"✅ Check-In Marked for: {self.last_name}\nTime: {tm}")
        else:
            if record[1] == "Pending":
                cur.execute('UPDATE attendance SET out_time=? WHERE id=?', (tm, record[0]))
                messagebox.showinfo("Success", f"✅ Check-Out Marked for: {self.last_name}\nTime: {tm}")
            else:
                messagebox.showinfo("Already Marked", f"⚠️ Both Check-In and Check-Out completed for {self.last_name} today!")
        
        conn.commit(); conn.close()
        self.show_user_panel()

    def check_auto_email_trigger(self):
        now = datetime.now().strftime('%H:%M')
        if now == "18:00" and not self.email_sent_today:
            self.generate_and_send_report()
            self.email_sent_today = True
        elif now == "00:01":
            self.email_sent_today = False
        self.root.after(60000, self.check_auto_email_trigger)

    def generate_and_send_report(self):
        try:
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            settings = cur.execute("SELECT report_email, app_password FROM settings WHERE id=1").fetchone()
            
            if not settings or not settings[0] or not settings[1]:
                conn.close(); return 
            
            to_email, app_password = settings[0], settings[1]
            today_date = datetime.now().strftime('%d-%m-%Y')
            
            query = f"""
                SELECT u.user_id as 'User ID', u.name as 'Name',
                       '{today_date}' as 'Date',
                       COALESCE(a.in_time, '-') as 'Check-In Time',
                       COALESCE(a.out_time, '-') as 'Check-Out Time',
                       CASE
                           WHEN a.in_time IS NULL THEN 'Absent'
                           WHEN a.out_time = 'Pending' THEN '-'
                           ELSE 'Present'
                       END as 'Status'
                FROM users u
                LEFT JOIN attendance a ON u.user_id = a.user_id AND a.date = '{today_date}'
            """
            df = pd.read_sql_query(query, conn)
            conn.close()

            if df.empty: return 

            excel_file = os.path.join(REPORTS_DIR, f"Daily_Report_{today_date}.xlsx")
            df.to_excel(excel_file, index=False)

            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(200, 10, txt=f"Daily Attendance Report - {today_date}", ln=True, align='C')
            pdf.set_font("Arial", size=10)
            pdf.cell(200, 10, txt="", ln=True) 
            
            for i, row in df.iterrows():
                row_str = f"ID: {row['User ID']} | Name: {row['Name']} | IN: {row['Check-In Time']} | OUT: {row['Check-Out Time']} | STATUS: {row['Status']}"
                pdf.cell(200, 10, txt=row_str, ln=True)
            
            pdf_file = os.path.join(REPORTS_DIR, f"Daily_Report_{today_date}.pdf")
            pdf.output(pdf_file)
            msg = MIMEMultipart()
            msg['From'] = to_email
            msg['To'] = to_email
            msg['Subject'] = f"Daily Attendance Report - {today_date}"
            msg.attach(MIMEText("Please find the attached Daily Attendance Reports.", 'plain'))

            for f_name in [excel_file, pdf_file]:
                with open(f_name, "rb") as f:
                    attach = MIMEApplication(f.read(), _subtype="pdf" if "pdf" in f_name else "xlsx")
                    attach.add_header('Content-Disposition', 'attachment', filename=os.path.basename(f_name))
                    msg.attach(attach)

            server = smtplib.SMTP('smtp.gmail.com', 587)
            server.starttls()
            server.login(to_email, app_password)
            server.send_message(msg)
            server.quit()
        except Exception as e: print(f"Auto-Email Error: {e}")

if __name__ == "__main__":
    root = Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()