from fastapi import APIRouter, Depends
from auth import get_current_user, get_db
import json

router = APIRouter(prefix="/fusion", tags=["Fusion"])

@router.get("")
def fusion_results(current_user: str = Depends(get_current_user)):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT file_type, result_json FROM history WHERE username=?", (current_user,))
    rows = cur.fetchall()
    conn.close()

    results = {r[0]: json.loads(r[1]) for r in rows}

    return {
        "status": "success",
        "fusion_summary": results
    }
