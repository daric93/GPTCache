import time
import pytest
import numpy as np

from gptcache.manager.scalar_data.base import CacheData, Question, Answer
from gptcache.manager.scalar_data.valkey_storage import ValkeyCacheStorage
from gptcache.utils import import_valkey

import_valkey()
from valkey import Valkey

# Test configuration
TEST_DBNAME = "gptcache_test"
TEST_HOST = "localhost"
TEST_PORT = 6379


@pytest.fixture(scope="function")
def valkey_client():
    """Provide a clean Valkey client for each test"""
    client = Valkey(host=TEST_HOST, port=TEST_PORT, decode_responses=False)

    # Before test: Reset configuration FIRST, then clear database
    try:
        # CRITICAL: Reset maxmemory BEFORE trying to flush
        client.config_set("maxmemory", "0")
        client.config_set("maxmemory-policy", "noeviction")
        client.config_set("maxmemory-samples", "5")
        # Now it's safe to flush
        client.flushall()
        client.flushdb()
    except Exception as e:
        print(f"Setup warning: {e}")

    time.sleep(0.1)  # Small delay to ensure cleanup

    yield client

    # After test: Reset configuration FIRST, then clear database
    try:
        # CRITICAL: Reset maxmemory BEFORE trying to flush
        client.config_set("maxmemory", "0")
        client.config_set("maxmemory-policy", "noeviction")
        client.config_set("maxmemory-samples", "5")
        # Now it's safe to flush
        client.flushall()
        client.flushdb()
    except Exception as e:
        print(f"Teardown warning: {e}")
    finally:
        client.close()


@pytest.fixture(scope="function")
def valkey_storage(valkey_client):
    """Provide a ValkeyCacheStorage instance for each test"""
    storage = ValkeyCacheStorage(
        global_key_prefix=TEST_DBNAME,
        host=TEST_HOST,
        port=TEST_PORT
    )

    yield storage

    # Cleanup after test
    try:
        # Reset config before closing
        storage.con.config_set("maxmemory", "0")
        storage.con.config_set("maxmemory-policy", "noeviction")
        storage.close()
    except Exception as e:
        print(f"Storage cleanup warning: {e}")


def test_normal(valkey_storage):
    """Test basic CRUD operations"""
    data = []
    for i in range(1, 10):
        data.append(
            CacheData(
                "question_" + str(i),
                ["answer_" + str(i)] * i,
                np.random.rand(5).astype(np.float32)
            )
        )
    ids = valkey_storage.batch_insert(data)

    # Verify inserted data
    for i, idx in enumerate(ids, start=1):
        result = valkey_storage.get_data_by_id(idx)
        assert result.question == f"question_{i}"
        assert result.answers[0].answer == f"answer_{i}"  # Changed from [0][0] to [0].answer
        assert all(np.equal(data[i - 1].embedding_data, result.embedding_data))

    # Test single insert
    q_id = valkey_storage.batch_insert(
        [CacheData("question_single", "answer_single", np.random.rand(5))]
    )[0]
    data_single = valkey_storage.get_data_by_id(q_id)
    assert data_single.question == "question_single"
    assert data_single.answers[0].answer == "answer_single"  # Changed from [0][0] to [0].answer

    time.sleep(0.1)

    # Test deletion operations
    assert len(valkey_storage.get_ids(True)) == 0
    valkey_storage.mark_deleted(ids[:3])
    assert set(valkey_storage.get_ids(True)) == set(ids[:3])
    assert valkey_storage.count(is_all=True) == 10
    assert valkey_storage.count() == 7
    valkey_storage.clear_deleted_data()
    assert valkey_storage.count(is_all=True) == 7


def test_with_deps(valkey_storage):
    """Test storage with question dependencies"""
    data_id = valkey_storage.batch_insert(
        [
            CacheData(
                Question.from_dict(
                    {
                        "content": "test_question",
                        "deps": [
                            {
                                "name": "text",
                                "data": "how many people in this picture",
                                "dep_type": 0,
                            },
                            {
                                "name": "image",
                                "data": "object_name",
                                "dep_type": 1,
                            },
                        ],
                    }
                ),
                "test_answer",
                np.random.rand(5),
            )
        ]
    )[0]

    ret = valkey_storage.get_data_by_id(data_id)
    assert ret.question.content == "test_question"
    assert ret.question.deps[0].name == "text"
    assert ret.question.deps[0].data == "how many people in this picture"
    assert ret.question.deps[0].dep_type == 0
    assert ret.question.deps[1].name == "image"
    assert ret.question.deps[1].data == "object_name"
    assert ret.question.deps[1].dep_type == 1


def test_create_on(valkey_storage):
    """Test timestamp tracking (create_on and last_access)"""
    valkey_storage.create()
    data = []
    for i in range(1, 10):
        data.append(
            CacheData(
                "question_" + str(i),
                ["answer_" + str(i)] * i,
                np.random.rand(5),
            )
        )
    ids = valkey_storage.batch_insert(data)

    # Get initial timestamps
    data_result = valkey_storage.get_data_by_id(ids[0])
    create_on1 = data_result.create_on
    last_access1 = data_result.last_access

    time.sleep(1)

    # Get updated timestamps
    data_result = valkey_storage.get_data_by_id(ids[0])
    create_on2 = data_result.create_on
    last_access2 = data_result.last_access

    # Verify create_on stays same but last_access changes
    assert create_on1 == create_on2
    assert last_access1 < last_access2


def test_session(valkey_storage):
    """Test session management"""
    data = []
    for i in range(1, 11):
        data.append(
            CacheData(
                "question_" + str(i),
                ["answer_" + str(i)] * i,
                np.random.rand(5),
                session_id=str(1 if i <= 5 else 0)
            )
        )
    ids = valkey_storage.batch_insert(data)

    # Verify session counts
    assert len(valkey_storage.list_sessions()) == 10
    assert len(valkey_storage.list_sessions(session_id="0")) == 5
    assert len(valkey_storage.list_sessions(session_id="1")) == 5
    assert len(valkey_storage.list_sessions(session_id="1", key=ids[0])) == 1

    sessions = valkey_storage.list_sessions(key=ids[0])
    assert len(sessions) == 1
    assert sessions[0].session_id == "1"

    # Test session deletion
    valkey_storage.delete_session(ids[:3])
    assert len(valkey_storage.list_sessions()) == 7


def test_cache_configuration():
    """Test Valkey cache configuration (maxmemory, policy, TTL) - standalone test"""
    # STEP 1: Create client, reset config, and COMPLETELY clear database
    setup_client = Valkey(host=TEST_HOST, port=TEST_PORT, decode_responses=False)

    try:
        # Reset to unlimited first
        setup_client.config_set("maxmemory", "0")
        setup_client.config_set("maxmemory-policy", "noeviction")
        # Now flush everything
        setup_client.flushall()
        setup_client.flushdb()
        # Wait for flush to complete
        time.sleep(0.5)
    finally:
        setup_client.close()

    # STEP 2: Now create storage with restrictive config on EMPTY database
    valkey_storage = None
    try:
        valkey_storage = ValkeyCacheStorage(
            global_key_prefix=TEST_DBNAME,
            host=TEST_HOST,
            port=TEST_PORT,
            maxmemory_samples=5,
            maxmemory="10mb",  # Use 10MB instead of 4MB to have more headroom
            policy="allkeys-lru",
            ttl=10
        )

        # Verify configuration was applied
        memory_conf = valkey_storage.con.config_get("maxmemory")
        assert memory_conf is not None
        assert memory_conf["maxmemory"] == "10485760"  # 10MB in bytes

        policy_conf = valkey_storage.con.config_get("maxmemory-policy")
        assert policy_conf is not None
        assert policy_conf['maxmemory-policy'] == "allkeys-lru"

        samples_conf = valkey_storage.con.config_get("maxmemory-samples")
        assert samples_conf is not None
        assert samples_conf['maxmemory-samples'] == "5"

        # Test TTL with minimal data
        ids = valkey_storage.batch_insert(
            [CacheData("q1", "a1", np.random.rand(5), session_id=1)]
        )
        ttl_value = valkey_storage.con.ttl(valkey_storage._ques.make_key(ids[0]))
        assert ttl_value is not None
        assert ttl_value > 0
        assert ttl_value <= 10

        time.sleep(2)
        ttl_value = valkey_storage.con.ttl(valkey_storage._ques.make_key(ids[0]))
        assert ttl_value < 10

    finally:
        # STEP 3: Always reset configuration
        if valkey_storage:
            try:
                # Reset maxmemory FIRST
                valkey_storage.con.config_set("maxmemory", "0")
                valkey_storage.con.config_set("maxmemory-policy", "noeviction")
                valkey_storage.con.config_set("maxmemory-samples", "5")
                # Now flush
                valkey_storage.con.flushall()
                valkey_storage.close()
            except Exception as e:
                print(f"Cleanup warning: {e}")

        # Final fallback cleanup
        try:
            cleanup_client = Valkey(host=TEST_HOST, port=TEST_PORT, decode_responses=False)
            cleanup_client.config_set("maxmemory", "0")
            cleanup_client.config_set("maxmemory-policy", "noeviction")
            cleanup_client.flushall()
            cleanup_client.close()
        except:
            pass


def test_empty_database(valkey_storage):
    """Test behavior with empty database"""
    # Should return None for non-existent key
    result = valkey_storage.get_data_by_id("999999")
    assert result is None

    # Should return empty list
    assert valkey_storage.get_ids(deleted=False) == []
    assert valkey_storage.count() == 0


def test_batch_operations(valkey_storage):
    """Test batch insert and retrieve operations"""
    # Create large batch
    batch_size = 50
    data = [
        CacheData(
            f"question_{i}",
            f"answer_{i}",
            np.random.rand(10).astype(np.float32)
        )
        for i in range(batch_size)
    ]

    ids = valkey_storage.batch_insert(data)
    assert len(ids) == batch_size

    # Verify all were inserted
    assert valkey_storage.count() == batch_size

    # Delete half
    valkey_storage.mark_deleted(ids[:batch_size // 2])
    assert valkey_storage.count() == batch_size // 2

    # Clear deleted
    valkey_storage.clear_deleted_data()
    assert valkey_storage.count(is_all=True) == batch_size // 2


def test_report_cache(valkey_storage):
    """Test cache reporting functionality"""
    valkey_storage.report_cache(
        user_question="What is AI?",
        cache_question="What is artificial intelligence?",
        cache_question_id=1,
        cache_answer="AI is...",
        similarity_value=0.95,
        cache_delta_time=0.05
    )

    # Verify report was stored (counter incremented)
    assert valkey_storage._counter.get() >= 1


def test_multiple_answer_types(valkey_storage):
    """Test storage with multiple answer types"""
    # Insert data with multiple answers
    data = CacheData(
        "question_multi",
        ["answer_1", "answer_2", "answer_3"],
        np.random.rand(5).astype(np.float32)
    )
    ids = valkey_storage.batch_insert([data])

    # Retrieve and verify
    result = valkey_storage.get_data_by_id(ids[0])
    assert result.question == "question_multi"
    assert len(result.answers) == 3
    assert result.answers[0].answer == "answer_1"  # Changed
    assert result.answers[1].answer == "answer_2"  # Changed
    assert result.answers[2].answer == "answer_3"  # Changed

def test_embedding_serialization(valkey_storage):
    """Test numpy array embedding serialization and deserialization"""
    # Create data with specific embedding
    original_embedding = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    data = CacheData(
        "question_embed",
        "answer_embed",
        original_embedding
    )
    ids = valkey_storage.batch_insert([data])

    # Retrieve and verify embedding
    result = valkey_storage.get_data_by_id(ids[0])
    assert result.embedding_data is not None
    assert np.allclose(result.embedding_data, original_embedding)
    assert result.embedding_data.dtype == np.float32


def test_add_session_manually(valkey_storage):
    """Test manual session addition"""
    # Insert data without session
    data = CacheData("question_no_session", "answer_no_session", np.random.rand(5))
    ids = valkey_storage.batch_insert([data])

    # Add session manually
    valkey_storage.add_session(
        question_id=ids[0],
        session_id="manual_session",
        session_question="question_no_session"
    )

    # Verify session was added
    sessions = valkey_storage.list_sessions(key=ids[0])
    assert len(sessions) == 1
    assert sessions[0].session_id == "manual_session"


def test_mark_and_retrieve_deleted(valkey_storage):
    """Test marking items as deleted and retrieving deleted IDs"""
    # Insert data
    data = [
        CacheData(f"question_{i}", f"answer_{i}", np.random.rand(5))
        for i in range(10)
    ]
    ids = valkey_storage.batch_insert(data)

    # Mark some as deleted
    deleted_ids = ids[3:7]
    valkey_storage.mark_deleted(deleted_ids)

    # Verify deleted IDs
    retrieved_deleted = valkey_storage.get_ids(deleted=True)
    assert set(retrieved_deleted) == set(deleted_ids)

    # Verify non-deleted IDs
    non_deleted = valkey_storage.get_ids(deleted=False)
    assert len(non_deleted) == 6
    for idx in deleted_ids:
        assert idx not in non_deleted


def test_counter_persistence(valkey_storage):
    """Test that counter persists across operations"""
    # Insert some data
    data1 = CacheData("question_1", "answer_1", np.random.rand(5))
    ids1 = valkey_storage.batch_insert([data1])

    # Counter should be at least 1
    counter_val = valkey_storage._counter.get()
    assert counter_val >= 1

    # Insert more data
    data2 = CacheData("question_2", "answer_2", np.random.rand(5))
    ids2 = valkey_storage.batch_insert([data2])

    # Counter should have incremented
    new_counter_val = valkey_storage._counter.get()
    assert new_counter_val > counter_val

    # IDs should be sequential
    assert ids2[0] > ids1[0]


def test_session_filtering(valkey_storage):
    """Test session filtering by session_id and key"""
    # Create data with different sessions
    data = [
        CacheData(f"question_{i}", f"answer_{i}", np.random.rand(5), session_id=f"session_{i % 3}")
        for i in range(9)
    ]
    ids = valkey_storage.batch_insert(data)

    # Test filter by session_id only
    session_0_results = valkey_storage.list_sessions(session_id="session_0")
    assert len(session_0_results) == 3

    session_1_results = valkey_storage.list_sessions(session_id="session_1")
    assert len(session_1_results) == 3

    # Test filter by key only
    key_results = valkey_storage.list_sessions(key=ids[0])
    assert len(key_results) == 1
    assert key_results[0].question_id == str(ids[0])

    # Test filter by both
    combined_results = valkey_storage.list_sessions(session_id="session_0", key=ids[0])
    assert len(combined_results) == 1
    assert combined_results[0].session_id == "session_0"
    assert combined_results[0].question_id == str(ids[0])


def test_empty_embedding(valkey_storage):
    """Test handling of None/empty embeddings"""
    # Insert data with None embedding
    data = CacheData("question_no_embed", "answer_no_embed", None)
    ids = valkey_storage.batch_insert([data])

    # Retrieve and verify
    result = valkey_storage.get_data_by_id(ids[0])
    assert result.question == "question_no_embed"
    assert result.embedding_data is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])