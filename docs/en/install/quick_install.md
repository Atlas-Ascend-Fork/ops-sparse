# Environment Deployment

Before the Quick Start or any tutorial operations, complete the basic environment setup by referring to the steps below, ensuring that the NPU driver, firmware, and CANN software (`Ascend-cann-toolkit` and `Ascend-cann-ops`) have been installed.

## Environment installation

This project provides multiple ways to set up the Ascend environment. Choose as needed.

> **Note**: The meanings of the build-time state and run-time state mentioned in this document are as follows. Choose according to the actual situation.
>
> - Build-time state: for the scenario of only building this project without running it, only the CANN toolkit package needs to be installed.
> - Run-time state: for the scenario of running this project (build-and-run or run-only), the driver and firmware, the CANN toolkit package, and the CANN ops package need to be installed.

|  Installation method  |  Usage  |  Applicable scenarios  |
| ----- | ------ | ------ |
|  CANNLab  | An all-in-one development platform providing a ready-to-run online Ascend environment, requiring no manual installation.<br>Currently provides single-node compute power, **with the latest commercial-release CANN package installed by default**. | For developers without Ascend devices.|
|  Docker  | The Docker image is an efficient deployment method, pre-integrated with the CANN package and required dependencies.<br>Currently applies only to the Atlas A2 products, and the OS supports only Ubuntu. **The latest commercial-release CANN package is installed by default**. |For developers with Ascend devices who need to set up an environment quickly.|
|  Manual installation  | Manually installs the CANN package and basic dependencies, with high flexibility. |For developers with Ascend devices who want to install the CANN package manually or experience the latest master branch capabilities.|

### Method 1: CANNLab

For developers without Ascend devices, you can directly use the CANNLab cloud development environment, namely the "**all-in-one development platform**", which provides an online, ready-to-run Ascend environment with the required drivers, firmware, software packages, and dependencies already installed — no manual installation needed.

> **Note**: The environment has the latest commercial-release CANN package installed by default; pay attention to software matching when downloading the source code. For more about the development platform, see the [CANNLab guide](https://gitcode.com/org/cann/discussions/54).

1. Enter the open-source project and click the "`CANNLab`" button, logging in with an authenticated HUAWEI CLOUD account. If you have not registered or authenticated, register and authenticate as prompted on the page.

   <img src="../../zh/figures/cloudIDE.png" alt="Cloud platform"  width="750px" height="85px">

2. Create an NPU environment and configure the specifications as prompted. After the cloud development environment starts, click "`Connect > WebIDE`" to enter the all-in-one development platform.
  
   The open-source project resources are located in the `/mnt/workspace/gitCode/${gitCode_id}` directory by default, where \${gitCode\_id\} denotes the developer's personal gitCode account.

   <img src="../../zh/figures/webIDE.png" alt="Cloud platform"  width="1000px" height="150px">

### Method 2: Docker deployment

For developers with Ascend devices who want to set up the Ascend environment quickly, deploy using the Docker image.

> **Note**:
>
> - The image file is large and takes some time to download; please wait patiently. For the docker command options, run `docker --help`.
> - The environment has the latest commercial-release CANN package installed by default; pay attention to software matching when downloading the source code.

1.**Install the driver and firmware (run-time dependency)**

For downloading and installing the Ascend driver and firmware on the host machine, see the "Prepare software packages" and "Install the NPU driver and firmware" chapters in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstWizard). The driver and firmware are run-time dependencies and can be omitted if you only build operators.

2.**Download the image**

- Step 1: Log in to the host machine as the root user. Ensure that the Docker engine (version 1.11.2 or later) is installed on the host machine.
- Step 2: Pull the image pre-integrated with the CANN software package and the dependencies required by `ops-sparse` from the [Ascend image repository](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884). The commands are as follows; choose by the actual architecture:

    ```bash
    # Example: pull the CANN development image for ARM architecture
    docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    # Example: pull the CANN development image for X86 architecture
    docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    ```

3.**Run Docker**

After the image is pulled, start the container with specific parameters so that the container can access the host machine's Ascend devices.

```bash
docker run --name cann_container --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info -v /etc/ascend_install.info:/etc/ascend_install.info -it swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops bash
```

| Parameter | Description | Notes |
| :--- | :--- | :--- |
| `--name cann_container` | Assigns a name to the container for easy management. | Customizable. |
| `--device /dev/davinci0` | Core: maps the host machine's NPU device card into the container; multiple NPU device cards can be mapped. | Must be adjusted to the actual situation: `davinci0` corresponds to the 0th NPU card in the system. Run `npu-smi info` on the host machine first, and modify this number according to the device IDs shown in the output (such as `NPU 0`, `NPU 1`).|
| `--device /dev/davinci_manager` | Maps the NPU device management interface. | - |
| `--device /dev/devmm_svm` | Maps the device memory management interface. | - |
| `--device /dev/hisi_hdc` | Maps the host-device communication interface. | - |
| `-v /usr/local/dcmi:/usr/local/dcmi` | Mounts the tools and libraries related to the device container management interface (DCMI). | - |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | Mounts the `npu-smi` tool. | Allows this command to run directly in the container to query NPU status and performance information.|
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | Key mount: maps the host machine's NPU driver libraries into the container. | - |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | Mounts the driver version information file. | - |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | Mounts the CANN software installation information file. | - |
| `-it` | Combination of `-i` (interactive) and `-t` (allocate a pseudo-terminal). | - |
| `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops` | Specifies the Docker image to run. | Ensure that this image name and tag exactly match the image pulled using `docker pull`. |
| `bash` | The command executed immediately after the container starts. | - |

### Method 3: Manual installation

For developers with Ascend devices who want to set up the Ascend environment manually, refer to the following steps.

#### Install the software

- **Scenario 1: Experience the latest master capabilities or develop based on the CANN weekly version**

    1. **Install the driver and firmware (run-time dependency)**

        For downloading and installation, see the "Prepare software packages" and "Install the NPU driver and firmware" chapters in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstWizard). The driver and firmware are run-time dependencies and can be omitted if you only build operators.

    2. **Install the CANN package**

        See [Quick CANN Installation](https://www.hiascend.com/cann/download), select the `Weekly version`, download the corresponding package by product series, CPU architecture, and operating system, and complete the installation following the commands on the page.

- **Scenario 2: Experience branch capabilities or develop based on a CANN stable version**

    See [Quick CANN Installation](https://www.hiascend.com/cann/download), select the `Stable version` (only CANN 9.0.0 and later are supported), download the corresponding package by product series, CPU architecture, and operating system, and complete the installation following the commands on the page.

> Note: If the commands provided on the Quick CANN Installation page execute the `.run` package starting with `./`, first run `chmod +x` on the downloaded `.run` package to grant execute permission.

#### Install basic dependencies

The basic dependencies of this project are as follows; make sure the version requirements are met.

- python >= 3.7.0 (recommended version <= 3.10)
- gcc >= 7.3.0
- cmake >= 3.16.0
- pigz (optional; improves packaging speed after installation; recommended version >= 2.4)
- dos2unix
- make
- patch
- googletest (a dependency only when running tests; recommended version [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0))
- eigen3 >= 3.3 (a dependency only when building/running tests that require Eigen, such as spmv_op and cube_spmm_1d; header-only; install with `sudo apt-get install -y libeigen3-dev` or `sudo yum install -y eigen3-devel`, or specify via `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3` or `${CANN_3RD_LIB_PATH}/eigen-3.4.0.tar.gz`)

The above dependencies can be installed with one click using the project script. The steps are as follows:

1. Download the source code.

    Download the branch source code matching the CANN version using the following command, replacing \${tag\_version\} with the branch tag name.

    ```bash
    git clone -b ${tag_version} https://gitcode.com/cann/ops-sparse.git
    cd ops-sparse
    ```
    
2. Install the dependencies.

    First run install\_deps.sh in the project root to install the above dependencies with one click, using the command below; if an unsupported system is encountered, adapt it yourself by referring to that file.

    ```bash
    bash install_deps.sh
    ```
    
    After installation, continue installing the Python third-party library dependencies using requirements.txt in the project root, with the command below.

    ```bash
    pip3 install -r requirements.txt
    ```

## Environment verification

After the CANN package is installed, verify that the environment and driver work properly.

- **Check the NPU device**

    ```bash
    # Run npu-smi; if the device information is displayed normally, the driver is working
    npu-smi info
    ```

- **Check the CANN version**

    ```bash
    arch=$(uname -m)
    # View the CANN toolkit package version information (default path installation); in the CANNLab scenario, replace /usr/local with /home/developer
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    # View the CANN ops package version information (default path installation); in the CANNLab scenario, replace /usr/local with /home/developer
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    ```

## Environment variable configuration

Choose the appropriate command as needed to make the environment variables take effect.

```bash
# Default path installation, taking the root user as an example (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/cann/set_env.sh
# Custom path installation
# source ${install_path}/cann/set_env.sh
```
