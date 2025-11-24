from fastapi import APIRouter, Depends, HTTPException
from auth import get_current_user, get_db
import json

router = APIRouter(prefix="/history", tags=["User History"])

@router.get("")
def get_user_history(current_user: str = Depends(get_current_user)):
    try:
        conn = get_db()
        rows = conn.execute(
            "SELECT id, file_type, result_json, created_at FROM history WHERE username = ? ORDER BY created_at DESC",
            (current_user,)
        ).fetchall()
        conn.close()

        history = []
        for (hid, file_type, result_json, created_at) in rows:
            history.append({
                "id": hid,
                "file_type": file_type,
                "result": json.loads(result_json),
                "created_at": created_at
            })

        return {"status": "success", "history": history}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching history: {e}")
