import datetime
from typing import List, Optional

import numpy as np

from gptcache.manager.scalar_data.base import (
    CacheStorage,
    CacheData,
    Question,
    QuestionDep,
    Answer,
)
from gptcache.utils import import_valkey

import_valkey()

# pylint: disable=C0413
from valkey import Valkey
from valkey.client import Pipeline

def get_valkey_models(global_key: str, valkey_connection: Valkey):
    """
    Get all the models for the given global key and valkey connection.

    Note: This is a simplified implementation using basic Valkey commands
    until valkey-om (equivalent of redis-om) is available.

    :param global_key: Global key will be used as a prefix for all the keys
    :type global_key: str
    :param valkey_connection: Valkey connection to use for all the models
    :type valkey_connection: Valkey
    """

    class Counter:
        """counter collection"""
        key_name = global_key + ":counter"
        database = valkey_connection

        @classmethod
        def incr(cls):
            cls.database.incr(cls.key_name)

        @classmethod
        def get(cls):
            value = cls.database.get(cls.key_name)
            if value is None:
                return 0
            # Handle both bytes and str return types
            if isinstance(value, bytes):
                return int(value.decode('utf-8'))
            return int(value)

    class ValkeyDataStore:
        """Base data store using Valkey hash operations"""

        def __init__(self, connection: Valkey, prefix: str):
            self.connection = connection
            self.prefix = prefix

        def make_key(self, pk):
            return f"{self.prefix}:{pk}"

        def save(self, pk, data: dict, pipeline: Pipeline = None):
            key = self.make_key(pk)
            conn = pipeline if pipeline else self.connection
            conn.hset(key, mapping=data)

        def get(self, pk):
            key = self.make_key(pk)
            return self.connection.hgetall(key)

        def delete(self, pk, pipeline: Pipeline = None):
            key = self.make_key(pk)
            conn = pipeline if pipeline else self.connection
            conn.delete(key)

        def find_by_field(self, field, value):
            """Simple scan-based search (not optimal for large datasets)"""
            pattern = f"{self.prefix}:*"
            results = []
            for key in self.connection.scan_iter(match=pattern):
                data = self.connection.hgetall(key)
                field_value = data.get(field.encode() if isinstance(field, str) else field)
                if field_value:
                    # Decode bytes for comparison
                    if isinstance(field_value, bytes):
                        field_value = field_value.decode('utf-8')
                    if field_value == str(value):
                        results.append((key, data))
            return results

        def update_field(self, pk, field, value):
            key = self.make_key(pk)
            self.connection.hset(key, field, value)

        def expire(self, pk, ttl, pipeline: Pipeline = None):
            key = self.make_key(pk)
            conn = pipeline if pipeline else self.connection
            conn.expire(key, ttl)

    class Questions(ValkeyDataStore):
        def __init__(self, connection: Valkey, global_key: str):
            super().__init__(connection, f"{global_key}:questions")

    class Sessions(ValkeyDataStore):
        def __init__(self, connection: Valkey, global_key: str):
            super().__init__(connection, f"{global_key}:sessions")

    class Report(ValkeyDataStore):
        def __init__(self, connection: Valkey, global_key: str):
            super().__init__(connection, f"{global_key}:report")

    return (
        Questions(valkey_connection, global_key),
        Sessions(valkey_connection, global_key),
        Report(valkey_connection, global_key),
        Counter,
    )


class ValkeyCacheStorage(CacheStorage):
    """
    Using Valkey to store cache data

    :param host: valkey host, default value 'localhost'
    :type host: str
    :param port: valkey port, default value 6379
    :type port: int
    :param global_key_prefix: A global prefix for keys against which data is stored.
    For example, for a global_key_prefix ='gptcache', keys would be constructed would look like this:
    gptcache:questions:abc123
    :type global_key_prefix: str
    :param maxmemory: Maximum memory to use for valkey cache storage
    :type maxmemory: str
    :param policy: Policy to use for eviction, default value 'allkeys-lru'
    :type policy: str
    :param ttl: Time to live for keys in seconds, default value None
    :type ttl: int
    :param maxmemory_samples: Number of keys to sample when evicting keys
    :type maxmemory_samples: int
    :param kwargs: Additional parameters to provide in order to create valkey connection

    Example:
        .. code-block:: python

            from gptcache.manager import CacheBase, manager_factory

            cache_store = CacheBase('valkey',
                host="localhost",
                port=6379,
                global_key_prefix="gptcache",
            )
            # or
            data_manager = manager_factory("valkey,faiss", data_dir="./workspace",
                scalar_params={
                    "host": "localhost",
                    "port": 6379,
                    "global_key_prefix": "gptcache",
                },
                vector_params={"dimension": 128},
            )
    """

    def __init__(
            self,
            global_key_prefix: str = "gptcache",
            host: str = "localhost",
            port: int = 6379,
            username: str = "",
            password: str = "",
            maxmemory: str = None,
            policy: str = None,
            ttl: int = None,
            maxmemory_samples: int = None,
            **kwargs
    ):
        self.con = Valkey(
            host=host,
            port=port,
            username=username if username else None,
            password=password if password else None,
            decode_responses=False,
            **kwargs
        )
        self.default_ttl = ttl
        self.global_key_prefix = global_key_prefix
        self.init_eviction_params(policy=policy, maxmemory=maxmemory, maxmemory_samples=maxmemory_samples, ttl=ttl)

        (
            self._ques,
            self._session,
            self._report,
            self._counter,
        ) = get_valkey_models(global_key_prefix, valkey_connection=self.con)

    def init_eviction_params(self, policy, maxmemory, maxmemory_samples, ttl):
        self.default_ttl = ttl
        if maxmemory:
            self.con.config_set("maxmemory", maxmemory)
        if policy:
            self.con.config_set("maxmemory-policy", policy)
        if maxmemory_samples:
            self.con.config_set("maxmemory-samples", maxmemory_samples)

    def create(self):
        pass

    def _serialize_embedding(self, embedding_data):
        """Serialize numpy array to bytes"""
        if embedding_data is None:
            return b""
        if isinstance(embedding_data, np.ndarray):
            return embedding_data.astype(np.float32).tobytes()
        return embedding_data

    def _deserialize_embedding(self, embedding_bytes):
        """Deserialize bytes to numpy array"""
        if not embedding_bytes or embedding_bytes == b"":
            return None
        return np.frombuffer(embedding_bytes, dtype=np.float32)

    def _insert(self, data: CacheData, pipeline: Pipeline = None):
        self._counter.incr()
        counter_value = self._counter.get()
        pk = str(counter_value)

        # Prepare answers
        answers = data.answers if isinstance(data.answers, list) else [data.answers]
        answers_serialized = []
        for answer in answers:
            answers_serialized.append({
                "answer": answer.answer if hasattr(answer, 'answer') else str(answer),
                "answer_type": int(answer.answer_type) if hasattr(answer, 'answer_type') else 0,
            })

        # Prepare dependencies
        all_deps = []
        if isinstance(data.question, Question) and data.question.deps is not None:
            for dep in data.question.deps:
                all_deps.append({
                    "dep_name": dep.name,
                    "dep_data": dep.data,
                    "dep_type": dep.dep_type,
                })

        # Serialize data
        question_text = data.question if isinstance(data.question, str) else data.question.content
        embedding_data = self._serialize_embedding(data.embedding_data)

        ques_data = {
            "question": question_text,
            "create_on": datetime.datetime.utcnow().isoformat(),
            "last_access": datetime.datetime.utcnow().isoformat(),
            "deleted": "0",
            "answers": str(answers_serialized),  # Store as string
            "deps": str(all_deps),  # Store as string
            "embedding": embedding_data
        }

        self._ques.save(pk, ques_data, pipeline)

        # Save session if provided
        if data.session_id:
            session_data = {
                "question_id": pk,
                "session_id": str(data.session_id),
                "session_question": question_text,
            }
            session_key = f"{data.session_id}:{pk}"
            self._session.save(session_key, session_data, pipeline)

        if self.default_ttl:
            self._ques.expire(pk, self.default_ttl, pipeline)

        return int(pk)

    def batch_insert(self, all_data: List[CacheData]):
        ids = []
        with self.con.pipeline() as pipeline:
            for data in all_data:
                ids.append(self._insert(data, pipeline=pipeline))
            pipeline.execute()
        return ids

    def get_data_by_id(self, key: str):
        key = str(key)
        data = self._ques.get(key)

        if not data or not data.get(b"question"):
            return None

        # Helper function to decode bytes
        def decode_value(value):
            if isinstance(value, bytes):
                return value.decode('utf-8')
            return str(value) if value else ""

        # Update last access
        self._ques.update_field(key, "last_access", datetime.datetime.utcnow().isoformat())

        # Deserialize data
        question = decode_value(data.get(b"question", b""))

        # Parse answers and return as Answer objects
        import ast
        answers_str = decode_value(data.get(b"answers", b"[]"))
        answers_list = ast.literal_eval(answers_str) if answers_str else []
        res_ans = [Answer(answer=item["answer"], answer_type=item["answer_type"]) for item in answers_list]

        # Parse deps
        deps_str = decode_value(data.get(b"deps", b"[]"))
        deps_list = ast.literal_eval(deps_str) if deps_str else []
        res_deps = [
            QuestionDep(item["dep_name"], item["dep_data"], item["dep_type"])
            for item in deps_list
        ]

        # Get embedding
        embedding_bytes = data.get(b"embedding", b"")
        embedding_data = self._deserialize_embedding(embedding_bytes)

        # Find sessions
        session_ids = []
        session_results = self._session.find_by_field("question_id", key)
        session_ids = [decode_value(data[1].get(b"session_id", b"")) for data in session_results]

        # Parse timestamps
        create_on_str = decode_value(data.get(b"create_on", b""))
        last_access_str = decode_value(data.get(b"last_access", b""))

        create_on = datetime.datetime.fromisoformat(create_on_str) if create_on_str else datetime.datetime.utcnow()
        last_access = datetime.datetime.fromisoformat(
            last_access_str) if last_access_str else datetime.datetime.utcnow()

        if self.default_ttl:
            self._ques.expire(key, self.default_ttl)

        return CacheData(
            question=question if not res_deps else Question(question, res_deps),
            answers=res_ans,
            embedding_data=embedding_data,
            session_id=session_ids,
            create_on=create_on,
            last_access=last_access,
        )

    def mark_deleted(self, keys):
        for key in keys:
            self._ques.update_field(str(key), "deleted", "-1")

    def clear_deleted_data(self):
        with self.con.pipeline() as pipeline:
            # Find all deleted questions
            pattern = f"{self.global_key_prefix}:questions:*"
            deleted_keys = []

            for key in self.con.scan_iter(match=pattern):
                data = self.con.hgetall(key)
                if data.get(b"deleted") == b"-1":
                    # Decode key to get pk
                    key_str = key.decode('utf-8') if isinstance(key, bytes) else key
                    pk = key_str.split(":")[-1]
                    deleted_keys.append(pk)
                    self._ques.delete(pk, pipeline)

            # Delete associated sessions
            for pk in deleted_keys:
                session_results = self._session.find_by_field("question_id", pk)
                for session_key, _ in session_results:
                    pipeline.delete(session_key)

            pipeline.execute()

    def get_ids(self, deleted=True):
        state = "-1" if deleted else "0"
        pattern = f"{self.global_key_prefix}:questions:*"
        res = []

        for key in self.con.scan_iter(match=pattern):
            data = self.con.hgetall(key)
            deleted_value = data.get(b"deleted", b"0")
            # Handle bytes
            if isinstance(deleted_value, bytes):
                deleted_value = deleted_value.decode('utf-8')

            if deleted_value == state:
                # Extract pk from key
                key_str = key.decode('utf-8') if isinstance(key, bytes) else key
                pk = key_str.split(":")[-1]
                res.append(int(pk))

        return res

    def count(self, state: int = 0, is_all: bool = False):
        pattern = f"{self.global_key_prefix}:questions:*"
        count = 0

        for key in self.con.scan_iter(match=pattern):
            if is_all:
                count += 1
            else:
                data = self.con.hgetall(key)
                deleted_value = data.get(b"deleted", b"0")
                # Handle bytes
                if isinstance(deleted_value, bytes):
                    deleted_value = deleted_value.decode('utf-8')

                if deleted_value == str(state):
                    count += 1

        return count

    def add_session(self, question_id, session_id, session_question):
        session_data = {
            "question_id": str(question_id),
            "session_id": str(session_id),
            "session_question": session_question,
        }
        session_key = f"{session_id}:{question_id}"
        self._session.save(session_key, session_data)

    def list_sessions(self, session_id=None, key=None):
        pattern = f"{self.global_key_prefix}:sessions:*"
        results = []

        def decode_value(value):
            if isinstance(value, bytes):
                return value.decode('utf-8')
            return str(value) if value else ""

        for session_key in self.con.scan_iter(match=pattern):
            data = self.con.hgetall(session_key)

            # Filter by conditions
            session_id_value = decode_value(data.get(b"session_id", b""))
            question_id_value = decode_value(data.get(b"question_id", b""))

            if session_id and session_id_value != str(session_id):
                continue
            if key and question_id_value != str(key):
                continue

            # Create a simple object to return
            class SessionObj:
                def __init__(self, sid, qid, question):
                    self.session_id = sid
                    self.question_id = qid
                    self.session_question = question

            results.append(SessionObj(
                session_id_value,
                question_id_value,
                decode_value(data.get(b"session_question", b""))
            ))

        return results

    def delete_session(self, keys: List[str]):
        keys = [str(key) for key in keys]
        with self.con.pipeline() as pipeline:
            for key in keys:
                session_results = self._session.find_by_field("question_id", key)
                for session_key, _ in session_results:
                    pipeline.delete(session_key)
            pipeline.execute()

    def report_cache(self, user_question, cache_question, cache_question_id, cache_answer, similarity_value,
                     cache_delta_time):
        self._counter.incr()
        pk = str(self._counter.get())

        report_data = {
            "user_question": user_question,
            "cache_question": cache_question,
            "cache_question_id": str(cache_question_id),
            "cache_answer": cache_answer,
            "similarity": str(similarity_value),
            "cache_delta_time": str(cache_delta_time),
            "cache_time": datetime.datetime.utcnow().isoformat(),
        }
        self._report.save(pk, report_data)

    def close(self):
        self.con.close()