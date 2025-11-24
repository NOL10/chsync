from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from passlib.context import CryptContext
from jose import jwt, JWTError
from pydantic import BaseModel
from datetime import datetime, timedelta
import sqlite3, json

router = APIRouter(prefix="/auth", tags=["Authentication"])

SECRET_KEY = "chrono_secret_key_2025"
ALGORITHM = "HS256"
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# DATABASE
def get_db():
    try:
        conn = sqlite3.connect("chronosync.db")
        conn.row_factory = sqlite3.Row  # This enables name-based access to columns
        
        # Create tables if they don't exist
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            email TEXT,
            password TEXT
        )""")
        
        conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            file_type TEXT,
            summary_json TEXT,
            file_paths TEXT,
            tags TEXT,
            created_at TEXT
        )""")
        
        conn.commit()
        return conn
    except Exception as e:
        print(f"Error connecting to database: {e}")
        raise

class RegisterModel(BaseModel):
    username: str
    email: str
    password: str

@router.post("/register")
def register(user: RegisterModel):
    conn = get_db()
    try:
        conn.execute("INSERT INTO users (username,email,password) VALUES (?,?,?)", 
                     (user.username, user.email, pwd_context.hash(user.password)))
        conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Username already exists")
    finally:
        conn.close()
    return {"status": "success", "message": "User registered"}

@router.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT username, password FROM users WHERE username=?", (form_data.username,))
    user = cur.fetchone()
    conn.close()

    if not user or not pwd_context.verify(form_data.password, user[1]):
        raise HTTPException(status_code=401, detail="Invalid login")

    token = jwt.encode(
        {"sub": user[0], "exp": datetime.utcnow() + timedelta(hours=6)},
        SECRET_KEY, algorithm=ALGORITHM
    )
    return {"access_token": token, "token_type": "bearer"}

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("sub")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
