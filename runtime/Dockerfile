# The context must be the installed prefix. No checkout or weight files.
ARG BASE
FROM ${BASE}
COPY . /opt/radeoncptc/
ENV PATH="/opt/radeoncptc/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1
RUN /opt/radeoncptc/bin/radeoncptc doctor --cpu
ENTRYPOINT ["/opt/radeoncptc/bin/radeoncptc"]
CMD ["--help"]
