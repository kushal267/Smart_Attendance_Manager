# 📸 Smart Attendance Manager

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Enabled-green)
![DeepFace](https://img.shields.io/badge/DeepFace-AI-orange)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-lightgrey)
![SQLite](https://img.shields.io/badge/SQLite-Database-blue?logo=sqlite)

## 🚀 Overview
**Smart Attendance Manager** is an AI-powered desktop application that automates attendance using facial recognition.
The system utilizes **DeepFace**, **OpenCV**, and **TensorFlow** to recognize registered users accurately while performing **liveness detection** to prevent fake attendance using photos.

The application is completely **offline**, stores all information locally using **SQLite**, and provides an intuitive **Tkinter GUI** for administrators and users and scheduled automated daily email dispatch

---

## 💾 Windows Installer
Download the latest 1-click Windows installer from the Releases section:
👉 [Download Smart_Attendance_Manager_Setup.exe](https://github.com/kushal267/Smart_Attendance_Manager/releases/tag/v1.0.0) *(sha256:393c43ab9acb9c655b520ade869ad5de8a068fc38187e47299bb8fd004967bd3)*

---

## ✨ Key Features
*   **Dual Panel System:** Separate administrative configuration and user biometric check-in terminals.
*   **Master Password Security:** Local SQLite database protection.
*   **DeepFace + OpenCV AI:** Highly accurate facial embedding and geometry detection.
*   **Liveness Detection:** Requires users to close their eyes/blink for 2 seconds to successfully mark attendance, preventing photo spoofing.
*   **Automated Emailing:** Automatically dispatches day-wise Excel reports at 6:00 PM via SMTP.
*   **Smart Local Storage:** Dynamically generates isolated database and dataset directories inside the user's local `Documents` folder to bypass Windows Administrator permission conflicts.
*   **Professional Windows Setup:** Packaged into a standalone executable using PyInstaller and Inno Setup.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|------------|----------|
| **Python 3** | Core Application Logic |
| **OpenCV & Haar Cascades** | Real-time Face Detection & Image Processing |
| **DeepFace & TensorFlow** | Deep Learning Facial Recognition |
| **SQLite3** | Secure Local Database Management |
| **Tkinter / PIL(pillow)** | Graphical User Interface (GUI) |
| **OpenPyXL** | Excel Report Generation & Formatting |
| **Pandas** | Excel Data Export (.xlsx) |
| **smtplib** | Automated Email Dispatch |
| **Pickle** | Local Storage of AI Face Embeddings/Models |
| **threading** | Background Tasks & Scheduled Operations |
| **PyInstaller** | Python Application → Windows Executable |
| **Inno Setup** | Windows Installer Packaging |
---

## 📸 Application Screenshots

### 1. Initial System Setup
On the very first launch, the software requires the creation of a Master Admin Password to secure the database. It instantly provisions a secure, permission-friendly data directory in the user's `Documents` folder.

![Setup Step 1](screenshots/initialsetup1.png)
![Setup Step 2](screenshots/initialsetup2.png)

### 2. Main Interface & Admin Dashboard
A clean dual-panel system separates daily user check-ins from administrative duties. 

![Main Panel](screenshots/main1.png)
![Admin Login](screenshots/main2.png)
![Dashboard](screenshots/dashboard.png)

### 3. AI Student Registration & Model Training
During registration, the administrator enters the student's name and the webcam captures 50 unique live facial frames to train the secure AI model locally.

![Registration Step 1](screenshots/registration1.png)
![Registration Step 2](screenshots/registration2.png)
![Registration Step 3](screenshots/registration3.png)
![Registration Step 4](screenshots/registration4.png)

### 4. User Database Management
Administrators can view, manage, and verify all registered users seamlessly via the internal SQLite database viewer.

![View Users](screenshots/viewuser.png)

### 5. Biometric Attendance Scanner & Liveness Detection
The user panel offers a completely contactless check-in/check-out terminal. To prevent spoofing, the recognized user must close their eyes for 2 seconds to log their timestamp.

![User Panel](screenshots/userpannel.png)
![Scanning](screenshots/attendance1.png)
![Marked](screenshots/attendance2.png)

### 6. View & Export Attendance Data
Administrators can view daily check-in and check-out timestamps and instantly export the records into a neatly formatted Microsoft Excel (`.xlsx`) file.

![Check Attendance](screenshots/attendancecheck.png)
![Export to Excel](screenshots/exportexcel.png)

### 7. Automated Email Settings
Administrators can configure the system to act as a background chron-job, automatically emailing the day-wise Excel attendance report to management at exactly 6:00 PM every day.

![Email Settings](screenshots/emailreporting.png)

### 8. Secure Local Folder Structure
To completely bypass strict Windows Administrator restrictions, the application intelligently generates all necessary folders (`Database`, `Dataset`, and `Attendance_Reports`) safely inside the user's local `Documents` directory. 

![Folder Structure](screenshots/document.png)
![Excel Export File](screenshots/document2.png)

---

## ⚙️ System Workflow
```text
Initial Admin Setup & Security Validation (Create admin Password, Create Local Data Directory, Initialize SQLite Database)
          ↓
Student Registration (Admin Enters User Details , 50 frames captured )
          ↓
AI Model Training (.pkl Generation, Generate DeepFace Embeddings, Save Data into SQLite )
          ↓
Live Biometric Recognition Scanning
          ↓
Liveness Verification (Detect Face and Compare with Registered Embedding ,Blink/Close Eyes for 2s,)
          ↓
Attendance Logged Securely in SQLite (Store Check-In Time, Store Check-Out Time)

          ↓
Excel Export & Automated Email Dispatch
```
---

# 💻 Installation
## End Users
1. Open the **Releases** section.
2. Download:
```
Smart_Attendance_Manager_Setup.exe
```
3. Run the installer.
4. Launch the application.

---

## Developers
### Clone Repository
```bash
git clone https://github.com/kushal267/Smart_Attendance_Manager.git
cd Smart_Attendance_Manager
```
### Create Virtual Environment
```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
### Install Dependencies
```bash
pip install -r requirements.txt
```
### Run Application
```bash
python gui.py
```
---

# 📊 Future Improvements

- Multi-Camera Terminal Support
- Cloud Database Integration
- Mobile Companion App
- Fingerprint Integration

# 👨‍💻 Developer

**Kushal Patel**

B.tech Computer Science and Engineering, AKTU

GitHub:
https://github.com/kushal267

LinkedIn:
https://www.linkedin.com/in/kushal-patel-5195bb381/

## ⚖️ License
**Copyright (c) 2026 Kushal Patel. All Rights Reserved.**
This project is intended for portfolio showcasing and educational evaluation. The source code may be viewed, but may not be copied, distributed, modified, or used for commercial purposes without explicit permission from the author.

## ⭐ Support
If you found this project helpful, please consider giving it a ⭐ on GitHub.
