from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class RecommendRequest(_message.Message):
    __slots__ = ("user_id", "device_type", "hour_of_day", "top_n", "retrieval_k")
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    DEVICE_TYPE_FIELD_NUMBER: _ClassVar[int]
    HOUR_OF_DAY_FIELD_NUMBER: _ClassVar[int]
    TOP_N_FIELD_NUMBER: _ClassVar[int]
    RETRIEVAL_K_FIELD_NUMBER: _ClassVar[int]
    user_id: str
    device_type: str
    hour_of_day: int
    top_n: int
    retrieval_k: int
    def __init__(self, user_id: _Optional[str] = ..., device_type: _Optional[str] = ..., hour_of_day: _Optional[int] = ..., top_n: _Optional[int] = ..., retrieval_k: _Optional[int] = ...) -> None: ...

class RecommendResponse(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[RecommendedItem]
    def __init__(self, items: _Optional[_Iterable[_Union[RecommendedItem, _Mapping]]] = ...) -> None: ...

class RecommendedItem(_message.Message):
    __slots__ = ("item_id", "score", "rank", "ctr_score", "cvr_score")
    ITEM_ID_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    CTR_SCORE_FIELD_NUMBER: _ClassVar[int]
    CVR_SCORE_FIELD_NUMBER: _ClassVar[int]
    item_id: str
    score: float
    rank: int
    ctr_score: float
    cvr_score: float
    def __init__(self, item_id: _Optional[str] = ..., score: _Optional[float] = ..., rank: _Optional[int] = ..., ctr_score: _Optional[float] = ..., cvr_score: _Optional[float] = ...) -> None: ...
