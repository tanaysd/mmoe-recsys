from __future__ import annotations

import logging
from concurrent import futures
from pathlib import Path

import grpc

from recsys_serving import recsys_pb2, recsys_pb2_grpc
from recsys_serving.feature_store import SqliteFeatureStore
from recsys_serving.pipeline import RecommendationPipeline
from recsys_serving.postprocess import PostprocessConfig

logger = logging.getLogger(__name__)


class RecommendationServicer(recsys_pb2_grpc.RecommendationServiceServicer):
    def __init__(self, pipeline: RecommendationPipeline) -> None:
        self._pipeline = pipeline

    def Recommend(self, request, context):
        top_n = request.top_n if request.top_n > 0 else 10
        retrieval_k = request.retrieval_k if request.retrieval_k > 0 else 200

        results = self._pipeline.recommend(
            user_id=request.user_id,
            device_type=request.device_type,
            hour_of_day=request.hour_of_day,
            top_n=top_n,
            retrieval_k=retrieval_k,
        )

        items = [
            recsys_pb2.RecommendedItem(
                item_id=r["item_id"],
                score=r["score"],
                rank=r["rank"],
                ctr_score=r["ctr_score"],
                cvr_score=r["cvr_score"],
            )
            for r in results
        ]
        return recsys_pb2.RecommendResponse(items=items)


def serve(
    artifacts_dir: Path,
    model_dir: Path,
    db_path: Path,
    port: int = 50051,
) -> None:
    feature_store = SqliteFeatureStore(db_path)
    pipeline = RecommendationPipeline(
        artifacts_dir=artifacts_dir,
        model_dir=model_dir,
        feature_store=feature_store,
    )
    servicer = RecommendationServicer(pipeline)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    recsys_pb2_grpc.add_RecommendationServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info(f"gRPC server started on port {port}")
    server.wait_for_termination()
