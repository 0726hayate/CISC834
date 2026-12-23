# The measurement tools at the versions the report states, each checked against the sha256 of the copy the study ran:
#   docker build --build-context designite=<folder with the study's DesigniteJava.jar and DPy-linux.zip> -t cisc834 .
# designite-tools.com serves DesigniteJava and DPy at unversioned URLs that now hold newer builds, so the build fails on their
# checksums unless the study's two files are given.
FROM scratch AS designite
ADD --chmod=644 --checksum=sha256:8324e6d1a5fc706295a3f46d3124c69e458315ebfbe62c1e364f48e2ca45e73b https://www.designite-tools.com/assets/DesigniteJava.jar /
ADD --chmod=644 --checksum=sha256:0cd22d8bedc57db26dad1b74068cc7d067d25ecda6800607ecba711bd1e6fda7 https://www.designite-tools.com/assets/DPy-linux.zip /

FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git unzip && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:1a16c654e67a72dadfa632969a457404ad1cc30c6375857fdcb393e0592ce3ba https://github.com/adoptium/temurin23-binaries/releases/download/jdk-23.0.2%2B7/OpenJDK23U-jre_x64_linux_hotspot_23.0.2_7.tar.gz /opt/jre.tgz
ADD --checksum=sha256:f974ba571f7bc01c73fffe11bade25fbc1f438698f9e9c00e416e8d65e9fbac2 https://github.com/pmd/pmd/releases/download/pmd_releases%2F7.28.0/pmd-dist-7.28.0-bin.zip /opt/pmd.zip
ADD --chmod=644 --checksum=sha256:08392413db7670fefb65edb462beeaf5dcfb6a7df9b5cc2af64dcaf99b6c80fa https://repo1.maven.org/maven2/com/github/tsantalis/refactoring-miner/3.1.6/refactoring-miner-3.1.6-all.jar /opt/
COPY --from=designite DesigniteJava.jar DPy-linux.zip /opt/
COPY --from=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a /uv /usr/local/bin/
COPY requirements.txt /opt/
RUN cd /opt && mkdir jre && tar xzf jre.tgz -C jre --strip-components 1 && unzip -q pmd.zip && unzip -q DPy-linux.zip -d dpy && chmod +x dpy/DPy \
    && rm jre.tgz pmd.zip DPy-linux.zip && UV_PYTHON_INSTALL_DIR=/opt/python uv venv -p 3.13.5 /opt/venv \
    && uv pip install -p /opt/venv --no-cache -r requirements.txt
ENV LC_ALL=C.UTF-8 PATH=/opt/venv/bin:/opt/jre/bin:/opt/pmd-bin-7.28.0/bin:/opt/dpy:$PATH
