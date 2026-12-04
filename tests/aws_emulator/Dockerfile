# AWS Emulator, used as the S3 server in tests. AWS publishes no image, only
# packages: https://docs.aws.amazon.com/emulator/latest/userguide/getting-started-docker.html
FROM public.ecr.aws/amazonlinux/amazonlinux:2023-minimal
ARG ARCH=x86_64
# RUN rather than ADD: Docker caches this layer, so tests build it once.
RUN curl -fsSL -o /tmp/aws-emulator.rpm \
        https://downloads.aws.com/aws-emulator/packages/aws-emulator/LTS/latest/aws-emulator-${ARCH}.rpm \
    && rpm -i /tmp/aws-emulator.rpm \
    && rm /tmp/aws-emulator.rpm
RUN mkdir -p /home/emulator && chown 1000:1000 /home/emulator
ENV HOME=/home/emulator EMULATOR_BIND_ADDRESS=0.0.0.0 EMULATOR_TELEMETRY=off
USER 1000
EXPOSE 9297
ENTRYPOINT ["aws-emulator"]
