FROM python:3.13-slim
RUN pip install --no-cache-dir numpy pandas matplotlib
ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1 HOME=/tmp
WORKDIR /tmp
USER 65534:65534
ENTRYPOINT ["python","-I","-"]
