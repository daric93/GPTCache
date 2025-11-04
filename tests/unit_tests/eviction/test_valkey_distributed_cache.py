import time
import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from valkey import Valkey

from gptcache.embedding import Onnx
from gptcache.manager import manager_factory, get_data_manager, CacheBase, VectorBase
from gptcache.manager.eviction import EvictionBase


class TestValkeyDistributedCache(unittest.TestCase):
    host: str = "localhost"
    port: int = 6379

    def setUp(self) -> None:
        self._clear_test_db()

    def tearDown(self) -> None:
        """Clean up after each test"""
        self._clear_test_db()
        # Clean up any leftover FAISS index files
        self._cleanup_faiss_index()

    @classmethod
    def _cleanup_faiss_index(cls):
        """Remove FAISS index files that might be left over"""
        faiss_files = ['faiss.index', './faiss.index']
        for f in faiss_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except Exception as e:
                    print(f"Warning: Could not remove {f}: {e}")

    @classmethod
    def _clear_test_db(cls):
        """Reset Valkey configuration and clear database"""
        v = Valkey(host=cls.host, port=cls.port)
        try:
            # CRITICAL: Reset maxmemory BEFORE trying to flush
            v.config_set("maxmemory", "0")
            v.config_set("maxmemory-policy", "noeviction")
            v.config_set("maxmemory-samples", "5")
            # Now it's safe to flush
            v.flushall()
            v.flushdb()
        except Exception as e:
            print(f"Cleanup warning: {e}")
        finally:
            v.close()
        time.sleep(0.1)

    def test_valkey_only_cache_eviction(self):
        manager = None
        try:
            manager = manager_factory("valkey,faiss",
                                      eviction_manager="valkey",
                                      scalar_params={"host": self.host, "port": self.port},
                                      vector_params={"dimension": 5},
                                      eviction_params=dict(host=self.host,
                                                           port=self.port,
                                                           maxmemory="100mb",
                                                           policy="allkeys-lru"))
            self.assertEqual(type(manager.eviction_base).__name__, "NoOpEviction")
            self.assertEqual(manager.eviction_base.policy, "")
            self.assertEqual(type(manager.s).__name__, "ValkeyCacheStorage")
        finally:
            if manager:
                manager.close()

    def test_eviction_base_str(self):
        data_manager = None
        data_manager2 = None
        try:
            data_manager = get_data_manager(cache_base="sqlite",
                                            vector_base=VectorBase("faiss", dimension=5),
                                            eviction_base="valkey"
                                            )
            self.assertIsNotNone(data_manager.eviction_base)
            self.assertEqual(type(data_manager.eviction_base).__name__, "ValkeyCacheEviction")

            data_manager2 = get_data_manager(cache_base="sqlite",
                                             vector_base=VectorBase("faiss", dimension=5),
                                             eviction_base="no_op_eviction"
                                             )
            self.assertIsNotNone(data_manager2.eviction_base)
            self.assertEqual(type(data_manager2.eviction_base).__name__, "NoOpEviction")
        finally:
            if data_manager:
                data_manager.close()
            if data_manager2:
                data_manager2.close()

    def test_valkey_sqlite_cache_eviction(self):
        with TemporaryDirectory(dir="./") as root:
            manager = None
            try:
                db_name = "sqlite"
                db_path = Path(root) / f"{db_name}.db"
                manager = manager_factory("sqlite,faiss",
                                          eviction_manager="valkey",
                                          scalar_params={
                                              "url": f"{db_name}:///" + str(db_path),
                                          },
                                          vector_params={"dimension": 5},
                                          eviction_params=dict(host=self.host,
                                                               port=self.port,
                                                               maxmemory="100mb",
                                                               policy="allkeys-lru"))

                self.assertEqual(type(manager.s).__name__, "SQLStorage")
                self.assertEqual(type(manager.eviction_base).__name__, "ValkeyCacheEviction")
                self.assertEqual(manager.eviction_base.policy, "allkeys-lru")
                self.assertEqual(manager.eviction_base._ttl, None)
            finally:
                if manager:
                    manager.close()

    def test_noeviction_policy(self):
        data_manager = None
        try:
            onnx = Onnx()
            dim = onnx.dimension
            data_manager = manager_factory("valkey,faiss",
                                           eviction_manager="valkey",
                                           scalar_params={"host": self.host, "port": self.port},
                                           vector_params={"dimension": dim},
                                           eviction_params={"host": self.host,
                                                            "port": self.port,
                                                            "maxmemory": "0",
                                                            "policy": "noeviction"}
                                           )
            questions = []
            answers = []
            idx_list = []
            for i in range(100):
                idx_list.append(i)
                questions.append(f'This is a question_{i}')
                answers.append(f'This is an answer_{i}')

            for idx, question, answer in zip(idx_list, questions, answers):
                embedding = onnx.to_embeddings(question)
                data_manager.save(
                    question=question,
                    answer=answer,
                    embedding_data=embedding
                )

            self.assertEqual(data_manager.s.count(), len(idx_list))
        finally:
            if data_manager:
                data_manager.close()

    def test_ttl(self):
        data_manager = None
        try:
            onnx = Onnx()
            dim = onnx.dimension
            data_manager = manager_factory("valkey,faiss",
                                           eviction_manager="valkey",
                                           scalar_params={"host": self.host, "port": self.port},
                                           vector_params={"dimension": dim},
                                           eviction_params={"host": self.host,
                                                            "port": self.port,
                                                            "maxmemory": "0",
                                                            "policy": "noeviction",
                                                            "ttl": 1}
                                           )
            questions = []
            answers = []
            idx_list = []
            embeddings = []
            for i in range(10):
                idx_list.append(i)
                questions.append(f'This is a question_{i}')
                answers.append(f'This is an answer_{i}')
                embeddings.append(onnx.to_embeddings(questions[-1]))

            data_manager.import_data(questions, answers, embedding_datas=embeddings,
                                     session_ids=[None for _ in range(len(questions))])
            time.sleep(5)
            self.assertEqual(data_manager.s.count(), 0)
        finally:
            if data_manager:
                data_manager.close()

    def test_valkey_only_config(self):
        data_manager = None
        try:
            onnx = Onnx()
            dim = onnx.dimension
            data_manager = get_data_manager(
                cache_base=CacheBase("valkey", host=self.host, port=self.port, maxmemory="100mb", policy="allkeys-lru"),
                vector_base=VectorBase("faiss", dimension=dim),
                eviction_base=EvictionBase("valkey", host=self.host, port=self.port))
            questions = []
            answers = []
            idx_list = []
            embeddings = []
            for i in range(10):
                idx_list.append(i)
                questions.append(f'This is a question_{i}')
                answers.append(f'This is an answer_{i}')
                embeddings.append(onnx.to_embeddings(questions[-1]))

            data_manager.import_data(questions, answers, embedding_datas=embeddings,
                                     session_ids=[None for _ in range(len(questions))])
            search_data = data_manager.search(embeddings[0], top_k=1)
            for res in search_data:
                self.assertEqual(data_manager.eviction_base.get(res[1]), "True")
        finally:
            if data_manager:
                data_manager.close()

    def test_valkey_only_with_no_op_eviction_config(self):
        data_manager = None
        try:
            onnx = Onnx()
            dim = onnx.dimension
            data_manager = get_data_manager(
                cache_base=CacheBase("valkey", host=self.host, port=self.port, maxmemory="100mb", policy="allkeys-lru"),
                vector_base=VectorBase("faiss", dimension=dim),
                eviction_base=EvictionBase("no_op_eviction"))
            questions = []
            answers = []
            idx_list = []
            embeddings = []
            for i in range(10):
                idx_list.append(i)
                questions.append(f'This is a question_{i}')
                answers.append(f'This is an answer_{i}')
                embeddings.append(onnx.to_embeddings(questions[-1]))

            data_manager.import_data(questions, answers, embedding_datas=embeddings,
                                     session_ids=[None for _ in range(len(questions))])
            search_data = data_manager.search(embeddings[0], top_k=1)
            for res in search_data:
                self.assertEqual(data_manager.eviction_base.get(res[1]), None)
        finally:
            if data_manager:
                data_manager.close()

    def test_cache_configuration(self):
        # First, ensure we start with clean slate
        cleanup_client = Valkey(host=self.host, port=self.port)
        try:
            cleanup_client.config_set("maxmemory", "0")
            cleanup_client.config_set("maxmemory-policy", "noeviction")
            cleanup_client.flushall()
            cleanup_client.flushdb()
        finally:
            cleanup_client.close()

        time.sleep(0.2)

        v = None
        try:
            # Use larger memory to avoid OOM
            e = EvictionBase("valkey", host=self.host, port=self.port, maxmemory="10mb", policy="allkeys-lru",
                             maxmemory_samples=5)

            memory_conf = e._valkey.config_get("maxmemory")
            self.assertIsNotNone(memory_conf)
            self.assertEqual(memory_conf["maxmemory"], "10485760")  # 10MB in bytes

            policy_conf = e._valkey.config_get("maxmemory-policy")
            self.assertIsNotNone(policy_conf)
            self.assertEqual(policy_conf['maxmemory-policy'], "allkeys-lru")

            samples_conf = e._valkey.config_get("maxmemory-samples")
            self.assertIsNotNone(samples_conf)
            self.assertEqual(samples_conf['maxmemory-samples'], "5")

            v = e._valkey
        finally:
            # Ensure we reset memory config
            if v:
                try:
                    v.config_set("maxmemory", "0")
                    v.config_set("maxmemory-policy", "noeviction")
                    v.flushall()
                except:
                    pass

    def test_ttl_access(self):
        # First, ensure we start with clean slate
        cleanup_client = Valkey(host=self.host, port=self.port)
        try:
            cleanup_client.config_set("maxmemory", "0")
            cleanup_client.config_set("maxmemory-policy", "noeviction")
            cleanup_client.flushall()
            cleanup_client.flushdb()
        finally:
            cleanup_client.close()

        time.sleep(0.2)

        v = None
        try:
            # Use larger memory limit to avoid OOM
            e = EvictionBase("valkey", host=self.host, port=self.port, maxmemory="10mb", policy="allkeys-lru",
                             maxmemory_samples=5, ttl=5)
            v = e._valkey

            e.put(["key"])
            value = e.get("key")
            self.assertEqual(value, "True")

            ttl = e._valkey.ttl("gptcache:evict:key")
            self.assertIsNotNone(ttl)
            self.assertGreater(ttl, 0)

            time.sleep(2)
            ttl = e._valkey.ttl("gptcache:evict:key")
            self.assertLess(ttl, 5)

            time.sleep(4)
            ttl = e._valkey.ttl("gptcache:evict:key")
            self.assertEqual(ttl, -2)

            value = e.get("key")
            self.assertIsNone(value)

            value = e.get("key1")
            self.assertIsNone(value)

            # Reset config before creating second eviction base
            v.config_set("maxmemory", "0")
            v.config_set("maxmemory-policy", "noeviction")
            v.flushall()
            time.sleep(0.1)

            e2 = EvictionBase("valkey", host=self.host, port=self.port, maxmemory="10mb", policy="allkeys-lru",
                              maxmemory_samples=5)
            e2.put(["key"])
            ttl = e2._valkey.ttl("gptcache:evict:key")
            self.assertEqual(e2.get("key"), "True")
            self.assertEqual(ttl, -1)
        finally:
            # Ensure we reset memory config
            if v:
                try:
                    v.config_set("maxmemory", "0")
                    v.config_set("maxmemory-policy", "noeviction")
                    v.flushall()
                except:
                    pass