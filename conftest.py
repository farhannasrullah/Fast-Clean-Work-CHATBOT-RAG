"""Dimuat pytest sebelum modul test: env di sini menang atas .env (load_dotenv tidak menimpa env yang ada).
Test tidak boleh menulis ke Firestore produksi, folder log asli, atau memakai SSO sungguhan."""
import os
import tempfile

os.environ.update({"LOG_DIR": tempfile.mkdtemp(prefix="kb-test-logs-"), "FIREBASE_CREDENTIALS": "",
                   "FIREBASE_PROJECT_ID": "", "AUTH_VERIFY_URL": "", "MAIN_WEB_LOGIN_URL": "", "PUBLIC_CHAT": "0",
                   "ATTENDANCE_FIREBASE_CREDENTIALS": "", "ATTENDANCE_FIREBASE_PROJECT_ID": "", "ATTENDANCE_API_URL": ""})
