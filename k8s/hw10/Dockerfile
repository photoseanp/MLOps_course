# Version image: base serving image + model baked into /seed (outside the PVC mount point)
FROM mlops-serve:base
ARG MODEL_VERSION=v1
ENV MODEL_VERSION=${MODEL_VERSION}
USER root
COPY build/model.onnx /seed/model.onnx
USER app
ENV MODEL_PATH=/seed/model.onnx
