from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from auth import get_current_user, get_db
import json

router = APIRouter(tags=["User History"])

@router.get("/history")
def get_user_history(current_user: str = Depends(get_current_user)):
    conn = get_db()

    try:
        # Check if the table exists
        table_check = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='history'"
        ).fetchone()
        
        if not table_check:
            return JSONResponse({"status": "success", "history": []})
            
        rows = conn.execute("""
            SELECT id, file_type, summary_json, file_paths, tags, created_at
            FROM history
            WHERE username = ?
            ORDER BY created_at DESC
        """, (current_user,)).fetchall()

        history = []
        for r in rows:
            try:
                history.append({
                    "id": r[0],
                    "file_type": r[1],
                    "summary": json.loads(r[2]) if r[2] else None,
                    "file_paths": json.loads(r[3]) if r[3] else [],
                    "tags": json.loads(r[4]) if r[4] else [],
                    "created_at": r[5],
                })
            except json.JSONDecodeError as e:
                print(f"Error parsing history entry {r[0]}: {e}")
                continue
                
        return JSONResponse({"status": "success", "history": history})
        
    except Exception as e:
        import traceback
        error_details = {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc()
        }
        print(f"Database error details: {error_details}")
        return JSONResponse(
            {
                "status": "error",
                "message": "Error fetching history",
                "error_details": str(e)
            },
            status_code=500
        )
        
    finally:
        conn.close()
