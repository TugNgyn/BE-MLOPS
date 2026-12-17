import hashlib

from learnguard_backend.services.student_keys import person_key


def test_person_key_uses_versioned_domain_and_is_stable() -> None:
    expected = hashlib.sha256(b"learnguard:person.v1:12345").hexdigest()[:16]
    assert person_key(12345) == expected
    assert person_key(12345) != person_key(12346)
