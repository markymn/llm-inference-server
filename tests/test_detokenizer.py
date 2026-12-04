from minillm.server.detokenizer import IncrementalDetokenizer


class CharTok:
    """Token i = chr(i); token 0 = special (skipped); 1 and 2 = two halves of 'é'."""

    def decode(self, ids, skip_special_tokens=True):
        raw = b""
        for i in ids:
            if i == 0 and skip_special_tokens:
                continue
            raw += {1: b"\xc3", 2: b"\xa9"}.get(i, chr(i).encode())
        return raw.decode("utf-8", errors="replace")


def feed(detok, text_or_ids):
    ids = [ord(c) for c in text_or_ids] if isinstance(text_or_ids, str) else text_or_ids
    out = ""
    for i in ids:
        out += detok.add(i)
        if detok.stopped:
            return out
    return out + detok.flush()


def test_plain_stream_reassembles():
    assert feed(IncrementalDetokenizer(CharTok()), "hello world") == "hello world"


def test_stop_string_is_cut_and_never_leaked():
    d = IncrementalDetokenizer(CharTok(), stop=["\nUser:"])
    emitted = []
    for c in "Hi there\nUser: more":
        emitted.append(d.add(ord(c)))
        if d.stopped:
            break
    assert "".join(emitted) == "Hi there" and d.stopped
    assert all("\n" not in e for e in emitted)  # the '\n' was held back, never emitted


def test_partial_stop_prefix_is_released_when_it_does_not_complete():
    d = IncrementalDetokenizer(CharTok(), stop=["END"])
    assert d.add(ord("E")) == ""  # might be the start of END
    assert d.add(ord("N")) == ""
    assert d.add(ord("x")) == "ENx"
    assert not d.stopped


def test_earliest_of_multiple_stops_wins():
    d = IncrementalDetokenizer(CharTok(), stop=["cd", "b"])
    assert feed(d, "abcd") == "a" and d.stopped


def test_incomplete_utf8_is_held_until_complete():
    d = IncrementalDetokenizer(CharTok())
    assert d.add(ord("x")) == "x"
    assert d.add(1) == ""  # first byte of é alone decodes to U+FFFD
    assert d.add(2) == "é"


def test_special_tokens_skipped():
    assert feed(IncrementalDetokenizer(CharTok()), [ord("a"), 0, ord("b")]) == "ab"
