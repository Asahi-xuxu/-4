using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

internal static class PortableStart
{
    private const int Port = 7860;
    private const string Url = "http://127.0.0.1:7860";

    [STAThread]
    private static void Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string python = Path.Combine(root, "main_runtime", "pythonw.exe");
        string app = Path.Combine(root, "portable_run.py");

        if (!File.Exists(python) || !File.Exists(app))
        {
            MessageBox.Show(
                "程序文件不完整。请重新解压整个文件夹，不能只复制启动程序。",
                "隐私保护人脸表情识别",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return;
        }

        Directory.CreateDirectory(Path.Combine(root, "outputs"));
        Directory.CreateDirectory(Path.Combine(root, ".models", "deepface"));
        Directory.CreateDirectory(Path.Combine(root, ".models", "matplotlib"));

        if (!PortIsOpen())
        {
            try
            {
                var startInfo = new ProcessStartInfo
                {
                    FileName = python,
                    Arguments = Quote(app),
                    WorkingDirectory = root,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                startInfo.EnvironmentVariables["DEEPFACE_HOME"] =
                    Path.Combine(root, ".models", "deepface");
                startInfo.EnvironmentVariables["MPLCONFIGDIR"] =
                    Path.Combine(root, ".models", "matplotlib");
                startInfo.EnvironmentVariables["GRADIO_ANALYTICS_ENABLED"] = "False";
                startInfo.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                startInfo.EnvironmentVariables["PYTHONUTF8"] = "1";
                startInfo.EnvironmentVariables["PRIVACY_FACE_GAN_PYTHON"] =
                    Path.Combine(root, "gan_runtime", "python.exe");
                Process.Start(startInfo);
            }
            catch (Exception error)
            {
                MessageBox.Show(
                    "无法启动程序：\n" + error.Message,
                    "启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }

            DateTime deadline = DateTime.UtcNow.AddMinutes(2);
            while (DateTime.UtcNow < deadline && !PortIsOpen())
            {
                Thread.Sleep(500);
            }

            if (!PortIsOpen())
            {
                MessageBox.Show(
                    "程序在 2 分钟内没有完成启动。请检查文件夹是否完整，或重新解压后再试。",
                    "启动超时",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Warning);
                return;
            }
        }

        try
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = Url,
                UseShellExecute = true
            });
        }
        catch (Exception error)
        {
            MessageBox.Show(
                "服务已经启动，但浏览器无法自动打开。\n请手动访问："
                    + Url + "\n\n" + error.Message,
                "浏览器启动失败",
                MessageBoxButtons.OK,
                MessageBoxIcon.Warning);
        }
    }

    private static bool PortIsOpen()
    {
        try
        {
            using (var client = new TcpClient())
            {
                IAsyncResult result = client.BeginConnect("127.0.0.1", Port, null, null);
                if (!result.AsyncWaitHandle.WaitOne(500))
                {
                    return false;
                }
                client.EndConnect(result);
                return true;
            }
        }
        catch
        {
            return false;
        }
    }

    private static string Quote(string value)
    {
        return "\"" + value.Replace("\"", "\\\"") + "\"";
    }
}
