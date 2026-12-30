import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from pymongo import ASCENDING, DESCENDING, MongoClient


# Patterns that must be masked before sensitive values reach logs or audit events.
_MASK_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{12,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token|client[_-]?secret)"
        r"\s*[:=]\s*['\"]?[^\s'\"]{4,}"
    ),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|$)"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<![\d.])[0-9]{3}[.\-]?[0-9]{3}[.\-]?[0-9]{3}(?![\d.])"),
)


def mask_sensitive_fields(value) -> str:
    """Return a string with secret and PII patterns replaced by [redacted]."""
    text = value if isinstance(value, str) else str(value)
    for pattern in _MASK_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


class MongoRepository:
    def __init__(self, uri: str, database_name: str, default_owner_id: str = "anonymous"):
        self.client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        self.client.admin.command("ping")
        self.database = self.client[database_name]
        self.conversations = self.database["conversations"]
        self.messages = self.database["messages"]
        self.ingestion_runs = self.database["knowledge_ingestion_runs"]
        self.default_owner_id = self._normalize_owner(default_owner_id) or "anonymous"
        self.conversations.create_index([("updated_at", DESCENDING)])
        self.conversations.create_index([("owner_id", ASCENDING), ("updated_at", DESCENDING)])
        self.messages.create_index(
            [("conversation_id", ASCENDING), ("sequence_number", ASCENDING)],
            unique=True,
        )
        self.messages.create_index([("turn_id", ASCENDING)])
        self.ingestion_runs.create_index([("started_at", DESCENDING)])

    @staticmethod
    def _normalize_owner(owner_id: Optional[str]) -> Optional[str]:
        if owner_id is None:
            return None
        text = str(owner_id).strip()
        return text[:200] if text else None

    def _owner_filter(self, owner_id: Optional[str]) -> dict:
        scope = self._normalize_owner(owner_id) if owner_id is not None else self.default_owner_id
        if not scope:
            scope = self.default_owner_id
        if scope == self.default_owner_id:
            # Legacy documents created before owner scoping are treated as belonging to the
            # default scope only; any other scope must match an explicit owner_id.
            return {"$or": [{"owner_id": scope}, {"owner_id": {"$exists": False}}]}
        return {"owner_id": scope}

    def create_conversation(self, title: str = "New conversation", owner_id: Optional[str] = None) -> dict:
        now = self._now()
        scope = self._normalize_owner(owner_id) if owner_id is not None else self.default_owner_id
        conversation = {
            "_id": str(uuid.uuid4()),
            "owner_id": scope or "anonymous",
            "title": title[:120],
            "created_at": now,
            "updated_at": now,
            "status": "active",
            "interaction_mode": "socratic",
            "summary": "",
            "discussed_topics": [],
            "user_provided_facts": [],
            "unanswered_questions": [],
            "current_stage": "opening",
            "next_sequence_number": 1,
        }
        self.conversations.insert_one(conversation)
        return self._public_conversation(conversation)

    def list_conversations(self, owner_id: Optional[str] = None) -> list[dict]:
        return [
            self._public_conversation(doc)
            for doc in self.conversations.find(self._owner_filter(owner_id)).sort("updated_at", DESCENDING)
        ]

    def get_conversation(self, conversation_id: str, owner_id: Optional[str] = None) -> Optional[dict]:
        query = {"_id": conversation_id, **self._owner_filter(owner_id)}
        conversation = self.conversations.find_one(query)
        return self._public_conversation(conversation) if conversation else None

    def delete_conversation(self, conversation_id: str, owner_id: Optional[str] = None) -> bool:
        owner_query = self._owner_filter(owner_id)
        deleted = self.conversations.delete_one({"_id": conversation_id, **owner_query})
        if deleted.deleted_count > 0:
            self.messages.delete_many({"conversation_id": conversation_id})
        return deleted.deleted_count > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: Optional[list[dict]] = None,
        reply_to_message_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        message_type: Optional[str] = None,
        model_metadata: Optional[dict] = None,
        owner_id: Optional[str] = None,
    ) -> dict:
        conversation = self.conversations.find_one({"_id": conversation_id, **self._owner_filter(owner_id)})
        if not conversation:
            raise ValueError("Conversation does not exist")
        sequence = conversation["next_sequence_number"]
        if role == "user" and not reply_to_message_id:
            previous = self.messages.find_one(
                {"conversation_id": conversation_id, "role": "assistant"},
                sort=[("sequence_number", DESCENDING)],
                projection={"_id": 1, "turn_id": 1},
            )
            if previous:
                reply_to_message_id = previous["_id"]
                turn_id = turn_id or str(uuid.uuid4())
        if reply_to_message_id:
            expected_role = "assistant" if role == "user" else "user"
            replied_to = self.messages.find_one({
                "_id": reply_to_message_id,
                "conversation_id": conversation_id,
                "role": expected_role,
            })
            if not replied_to:
                raise ValueError(
                    f"Reply target must be a {expected_role} message in this conversation"
                )
        message_id = str(uuid.uuid4())
        message = {
            "_id": message_id,
            "conversation_id": conversation_id,
            "turn_id": turn_id or str(uuid.uuid4()),
            "sequence_number": sequence,
            "role": role,
            "message_type": message_type or ("guiding_question" if role == "assistant" else "user_input"),
            "content": content,
            "reply_to_message_id": reply_to_message_id,
            "created_at": self._now(),
            "model_metadata": model_metadata,
            "sources": sources or [],
        }
        self.messages.insert_one(message)
        updates = {"$set": {"updated_at": message["created_at"]},
                   "$inc": {"next_sequence_number": 1}}
        if role == "user":
            updates["$push"] = {
                "user_provided_facts": {
                    "statement": content,
                    "source_message_id": message_id,
                }
            }
            if conversation.get("reflection_state"):
                updates["$set"]["reflection_state.last_student_answer"] = content
            if reply_to_message_id:
                updates["$pull"] = {
                    "unanswered_questions": {
                        "assistant_message_id": reply_to_message_id,
                    }
                }
        elif role == "assistant" and content.rstrip().endswith("?"):
            updates["$push"] = {
                "unanswered_questions": {
                    "question": content,
                    "assistant_message_id": message_id,
                }
            }
        self.conversations.update_one({"_id": conversation_id, **self._owner_filter(owner_id)}, updates)
        return self._public_message(message)

    def get_messages(self, conversation_id: str, limit: int = 20, owner_id: Optional[str] = None) -> list[dict]:
        if not self.conversations.find_one({"_id": conversation_id, **self._owner_filter(owner_id)}):
            return []
        cursor = (
            self.messages.find({"conversation_id": conversation_id})
            .sort("sequence_number", DESCENDING)
            .limit(limit)
        )
        messages = list(cursor)
        messages.reverse()
        return [self._public_message(message) for message in messages]

    def update_title(self, conversation_id: str, title: str, owner_id: Optional[str] = None) -> None:
        self.conversations.update_one(
            {"_id": conversation_id, **self._owner_filter(owner_id)},
            {"$set": {"title": title[:120], "updated_at": self._now()}},
        )

    def update_reflection_state(
        self, conversation_id: str, reflection_state: dict, owner_id: Optional[str] = None
    ) -> None:
        self.conversations.update_one(
            {"_id": conversation_id, **self._owner_filter(owner_id)},
            {"$set": {
                "reflection_state": reflection_state,
                "current_stage": "awaiting_user_reflection",
                "awaiting_user_reflection": True,
                "updated_at": self._now(),
            }},
        )

    def update_conversation_state(
        self,
        conversation_id: str,
        stage: str,
        sources: Optional[list[dict]] = None,
        owner_id: Optional[str] = None,
    ) -> None:
        update = {"$set": {"current_stage": stage, "updated_at": self._now()}}
        if stage == "awaiting_user_reflection":
            update["$set"]["awaiting_user_reflection"] = True
        elif stage not in {"opening", "project_analysis"}:
            update["$set"]["awaiting_user_reflection"] = False
        if sources:
            topics = sorted({
                str(source["category_id"])
                for source in sources
                if source.get("category_id")
            })
            if topics:
                update["$addToSet"] = {"discussed_topics": {"$each": topics}}
        self.conversations.update_one({"_id": conversation_id, **self._owner_filter(owner_id)}, update)

    def start_ingestion_run(self, dataset_version: str, embedding_model: str) -> str:
        run_id = str(uuid.uuid4())
        self.ingestion_runs.insert_one({
            "_id": run_id,
            "dataset_version": dataset_version,
            "embedding_model": embedding_model,
            "embedding_version": None,
            "status": "running",
            "started_at": self._now(),
            "completed_at": None,
            "documents_processed": 0,
            "chunks_generated": 0,
            "embeddings_generated": 0,
            "failures": 0,
            "execution_statistics": {},
        })
        return run_id

    def finish_ingestion_run(self, run_id: str, report: dict, status: str) -> None:
        safe_report = {
            key: value
            for key, value in report.items()
            if key not in {"failed_documents"}
        }
        safe_report["failed_documents_count"] = len(report.get("failed_documents", []))
        update = {
            "status": status,
            "completed_at": self._now(),
            "dataset_version": report.get("dataset_version"),
            "embedding_version": report.get("embedding_version"),
            "schema_version": report.get("schema_version"),
            "chunking_version": report.get("chunking_version"),
            "documents_processed": report.get("records_processed", 0),
            "chunks_generated": report.get("chunks_created", 0),
            "embeddings_generated": report.get("embeddings_generated", 0),
            "failures": len(report.get("failed_documents", [])),
            "execution_statistics": safe_report,
        }
        self.ingestion_runs.update_one({"_id": run_id}, {"$set": update})

    def latest_ingestion_run(self) -> Optional[dict]:
        run = self.ingestion_runs.find_one(sort=[("started_at", DESCENDING)])
        return self._public_document(run) if run else None

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @classmethod
    def _public_document(cls, document: dict) -> dict:
        result = dict(document)
        result["id"] = str(result.pop("_id"))
        for key in ("created_at", "updated_at", "started_at", "completed_at"):
            if isinstance(result.get(key), datetime):
                result[key] = result[key].isoformat()
        return result

    @classmethod
    def _public_conversation(cls, conversation: dict) -> dict:
        return cls._public_document(conversation)

    @classmethod
    def _public_message(cls, message: dict) -> dict:
        result = cls._public_document(message)
        if isinstance(result.get("created_at"), datetime):
            result["created_at"] = result["created_at"].isoformat()
        return result
