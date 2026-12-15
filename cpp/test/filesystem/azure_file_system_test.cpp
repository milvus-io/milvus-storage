// Copyright 2024 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Azure-specific unit tests ported from Arrow v23 azurefs_test.cc.
// These test AzureOptions and AzureFileSystem initialization without
// requiring a running Azure/Azurite instance.

#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <functional>
#include <initializer_list>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <boost/asio.hpp>
#include <arrow/result.h>
#include <arrow/util/future.h>
#include <arrow/util/io_util.h>
#include <azure/core/http/http.hpp>
#include <azure/storage/blobs.hpp>
#include <azure/storage/files/datalake.hpp>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/filesystem/azure/azurefs.h"
#include "milvus-storage/filesystem/azure/azurefs_internal.h"

namespace milvus_storage::fs {

TEST(AzureErrorRequestIdTest, SDKRequestId) {
  auto response =
      std::make_unique<Azure::Core::Http::RawResponse>(1, 1, Azure::Core::Http::HttpStatusCode::Forbidden, "Forbidden");
  response->SetHeader("x-ms-request-id", "header-request-id");
  response->SetHeader("authorization", "must-not-be-logged");
  Azure::Core::RequestFailedException exception(response);
  exception.RequestId = "sdk-request-id";
  exception.ErrorCode = "AuthorizationFailure";
  const auto status = internal::AzureExceptionToStatus(exception, "HeadBlob");
  EXPECT_TRUE(status.IsIOError());
  EXPECT_NE(status.message().find("request_id:sdk-request-id"), std::string::npos);
  EXPECT_EQ(status.message().find("header-request-id"), std::string::npos);
  EXPECT_EQ(status.message().find("must-not-be-logged"), std::string::npos);
  const auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr);
  EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorAccessDenied);
  EXPECT_NE(detail->extra_info().find("request_id:sdk-request-id"), std::string::npos);
}

TEST(AzureErrorRequestIdTest, ResponseHeadersForClassifiedAndUnclassifiedErrors) {
  for (const auto http_status :
       {Azure::Core::Http::HttpStatusCode::NotFound, Azure::Core::Http::HttpStatusCode::BadRequest}) {
    SCOPED_TRACE(static_cast<int>(http_status));
    auto response = std::make_unique<Azure::Core::Http::RawResponse>(1, 1, http_status, "error");
    response->SetHeader("X-Ms-Request-Id", "azure-header-request-id");
    response->SetHeader("x-ms-client-request-id", "client-id-not-server-id");
    Azure::Core::RequestFailedException exception(response);
    // Exercise the fallback independently of SDK header marshalling.
    exception.RequestId.clear();
    const auto status = internal::AzureExceptionToStatus(exception, "HeadBlob");
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.message().find("request_id:azure-header-request-id"), std::string::npos);
    EXPECT_EQ(status.message().find("client-id-not-server-id"), std::string::npos);
    const auto detail = ExtendStatusDetail::UnwrapStatus(status);
    if (http_status == Azure::Core::Http::HttpStatusCode::NotFound) {
      ASSERT_NE(detail, nullptr);
      EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorNotFound);
      EXPECT_NE(detail->extra_info().find("request_id:azure-header-request-id"), std::string::npos);
    } else {
      EXPECT_EQ(detail, nullptr);
    }
  }
}

TEST(AzureErrorRequestIdTest, MappedNotFoundPreservesErrno) {
  auto response =
      std::make_unique<Azure::Core::Http::RawResponse>(1, 1, Azure::Core::Http::HttpStatusCode::NotFound, "Not Found");
  response->SetHeader("x-ms-request-id", "head-blob-request-id");
  const Azure::Core::RequestFailedException exception(response);
  const auto not_found = arrow::Status::IOError("Path does not exist 'container/blob'")
                             .WithDetail(arrow::internal::StatusDetailFromErrno(ENOENT));
  const auto status = internal::WithAzureRequestId(not_found, exception);
  EXPECT_TRUE(status.IsIOError());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
  EXPECT_EQ(status.message(), "Path does not exist 'container/blob' [request_id:head-blob-request-id]");
}

TEST(AzureErrorRequestIdTest, MissingRequestId) {
  Azure::Core::RequestFailedException exception("client setup failed");
  const auto status = internal::AzureExceptionToStatus(exception, "HeadBlob");
  EXPECT_EQ(status.message(), "HeadBlob Azure Error: [] client setup failed");
  EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(status), nullptr);
}

TEST(AzureErrorRequestIdTest, TransportErrorWithoutResponse) {
  Azure::Core::Http::TransportException exception("connection refused");
  const auto status = internal::AzureExceptionToStatus(exception, "HeadBlob");
  EXPECT_NE(status.message().find("connection refused"), std::string::npos);
  EXPECT_EQ(status.message().find("request_id:"), std::string::npos);
  const auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr);
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientNetwork);
}

// ============================================================================
// AzureFileSystem initialization tests (no network required)
// ============================================================================

TEST(AzureFileSystem, InitializingFilesystemWithoutAccountNameFails) {
  AzureOptions options;
  ASSERT_FALSE(options.ConfigureAccountKeyCredential("account_key").ok());

  ASSERT_TRUE(options.ConfigureClientSecretCredential("tenant_id", "client_id", "client_secret").ok());
  ASSERT_FALSE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithDefaultCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureDefaultCredential().ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithDefaultCredentialImplicitly) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  AzureOptions explicitly_default_options;
  explicitly_default_options.account_name = "dummy-account-name";
  ASSERT_TRUE(explicitly_default_options.ConfigureDefaultCredential().ok());
  ASSERT_TRUE(options.Equals(explicitly_default_options));
}

TEST(AzureFileSystem, InitializeWithAnonymousCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithClientSecretCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureClientSecretCredential("tenant_id", "client_id", "client_secret").ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithManagedIdentityCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureManagedIdentityCredential().ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());

  ASSERT_TRUE(options.ConfigureManagedIdentityCredential("specific-client-id").ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithCLICredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureCLICredential().ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithWorkloadIdentityCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureWorkloadIdentityCredential().ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, InitializeWithEnvironmentCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureEnvironmentCredential().ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, OptionsCompare) {
  AzureOptions options;
  EXPECT_TRUE(options.Equals(options));
}

TEST(AzureFileSystem, ReadOperationsReturnTransportErrors) {
  // Reserve a loopback port without listening so connections are refused.
  const arrow::internal::FileDescriptor socket(::socket(AF_INET, SOCK_STREAM, 0));
  ASSERT_GE(socket.fd(), 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(socket.fd(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)), 0);
  socklen_t address_size = sizeof(address);
  ASSERT_EQ(::getsockname(socket.fd(), reinterpret_cast<sockaddr*>(&address), &address_size), 0);

  AzureOptions options;
  options.account_name = "account";
  options.blob_storage_scheme = "http";
  options.blob_storage_authority = "127.0.0.1:" + std::to_string(ntohs(address.sin_port));
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs_result = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs_result.ok()) << fs_result.status();
  const auto file_result = fs_result.ValueOrDie()->OpenInputFile("container/blob");
  ASSERT_TRUE(file_result.ok()) << file_result.status();
  const auto file = file_result.ValueOrDie();

  for (const bool read_at : {false, true}) {
    SCOPED_TRACE(read_at ? "ReadAt" : "GetSize");
    EXPECT_NO_THROW({
      char buffer = 0;
      const auto result = read_at ? file->ReadAt(0, 1, &buffer) : file->GetSize();
      ASSERT_FALSE(result.ok());
      const auto detail = ExtendStatusDetail::UnwrapStatus(result.status());
      ASSERT_NE(detail, nullptr) << result.status();
      EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientNetwork);
      EXPECT_TRUE(detail->retryable());
      EXPECT_FALSE(detail->extra_info().empty());
      EXPECT_NE(result.status().message().find("127.0.0.1"), std::string::npos);
    });
  }
  ASSERT_TRUE(file->Close().ok());
}

// ============================================================================
// AzureOptions::FromUri tests (no network required)
// ============================================================================

class TestAzureFileSystem {
  public:
  static void SetHierarchicalNamespaceSupport(AzureFileSystem& fs, int support) {
    fs.ForceCachedHierarchicalNamespaceSupport(support);
  }
};

class TestAzureOptions : public ::testing::Test {
  protected:
  static void ConfigureToken(AzureOptions& options,
                             std::shared_ptr<Azure::Core::Credentials::TokenCredential> credential) {
    options.token_credential_ = std::move(credential);
  }
};

namespace {
// Send the response in two pieces so tests can delay either the headers or the body.
class DelayedAzureServer {
  using Tcp = boost::asio::ip::tcp;
  using Response = std::pair<std::string, std::string>;

  public:
  explicit DelayedAzureServer(std::function<Response(const std::string&)> respond)
      : respond_(std::move(respond)), thread_([this] {
          Accept();
          io_.run();
        }) {}

  ~DelayedAzureServer() {
    io_.stop();
    thread_.join();
  }

  std::string address() const { return "127.0.0.1:" + std::to_string(port_); }

  private:
  struct Connection {
    explicit Connection(boost::asio::io_context& io) : socket(io), timer(io) {}
    Tcp::socket socket;
    boost::asio::steady_timer timer;
    boost::asio::streambuf request;
    Response response;
  };

  void Accept() {
    auto conn = std::make_shared<Connection>(io_);
    acceptor_.async_accept(conn->socket, [this, conn](auto error) {
      if (error) {
        return;
      }
      Accept();
      boost::asio::async_read_until(conn->socket, conn->request, "\r\n\r\n", [this, conn](auto read_error, size_t) {
        if (read_error) {
          return;
        }
        std::string line;
        std::getline(std::istream(&conn->request), line);
        conn->response = respond_(line);
        boost::asio::async_write(
            conn->socket, boost::asio::buffer(conn->response.first), [conn](auto write_error, size_t) {
              if (write_error || conn->response.second.empty()) {
                return;
              }
              conn->timer.expires_after(std::chrono::milliseconds(1500));
              conn->timer.async_wait([conn](auto timer_error) {
                if (!timer_error) {
                  boost::asio::async_write(conn->socket, boost::asio::buffer(conn->response.second),
                                           [conn](auto, size_t) {});
                }
              });
            });
      });
    });
  }

  boost::asio::io_context io_;
  Tcp::acceptor acceptor_{io_, {boost::asio::ip::address_v4::loopback(), 0}};
  unsigned short port_ = acceptor_.local_endpoint().port();
  std::function<Response(const std::string&)> respond_;
  std::thread thread_;
};

AzureOptions LoopbackOptions(const DelayedAzureServer& server, int64_t timeout_ms) {
  AzureOptions options;
  options.account_name = "account";
  options.blob_storage_scheme = "http";
  options.blob_storage_authority = server.address();
  options.dfs_storage_scheme = "http";
  options.dfs_storage_authority = server.address();
  options.request_timeout_ms = timeout_ms;
  return options;
}

void CheckDataDeadline(const arrow::Status& status) {
  const auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr) << status;
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientTimeout);
  EXPECT_TRUE(detail->retryable());
}

std::pair<std::string, std::string> DelayEmptyResponse(const std::string&) {
  return {{}, "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n"};
}

class FailingTokenCredential final : public Azure::Core::Credentials::TokenCredential {
  public:
  FailingTokenCredential() : TokenCredential("synthetic") {}
  Azure::Core::Credentials::AccessToken GetToken(const Azure::Core::Credentials::TokenRequestContext&,
                                                 const Azure::Core::Context&) const override {
    throw Azure::Core::Credentials::AuthenticationException("synthetic-secret-must-not-leak");
  }
};

void CheckAuthenticationFailure(const arrow::Status& status) {
  EXPECT_TRUE(status.IsIOError()) << status;
  EXPECT_EQ(status.message(), "Azure authentication failed");
  EXPECT_EQ(status.message().find("synthetic-secret-must-not-leak"), std::string::npos);
  // Authentication failed locally, without a remote response to classify.
  EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(status), nullptr);
}
}  // namespace

TEST(AzureFileSystem, DataDeadlineCanBeDisabledForSlowMetadata) {
  const std::string head =
      "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n"
      "ETag: \"test\"\r\nLast-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\n"
      "x-ms-creation-time: Wed, 01 Jan 2025 00:00:00 GMT\r\nx-ms-server-encrypted: true\r\n\r\n";
  DelayedAzureServer server([&](const auto&) { return std::make_pair(std::string(), head); });
  for (const int64_t timeout_ms : {300, 0}) {
    auto options = LoopbackOptions(server, timeout_ms);
    ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
    const auto fs = AzureFileSystem::Make(options);
    ASSERT_TRUE(fs.ok()) << fs.status();
    const auto file = (*fs)->OpenInputFile("container/blob");
    ASSERT_TRUE(file.ok()) << file.status();
    const auto size = (*file)->GetSize();
    if (timeout_ms > 0) {
      CheckDataDeadline(size.status());
    } else {
      ASSERT_TRUE(size.ok()) << size.status();
      EXPECT_EQ(*size, 2);
    }
  }
}

TEST(AzureFileSystem, DataDeadlineDuringServerBusyRetryReachesFfiAsTimeout) {
  DelayedAzureServer server([](const auto&) {
    return std::pair<std::string, std::string>{
        "HTTP/1.1 503 Server Busy\r\nx-ms-error-code: ServerBusy\r\nx-ms-retry-after-ms: 450\r\n"
        "Content-Length: 0\r\nConnection: close\r\n\r\n",
        {}};
  });
  for (const int64_t timeout_ms : {300, 0}) {
    SCOPED_TRACE(timeout_ms);
    auto options = LoopbackOptions(server, timeout_ms);
    ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
    const auto fs = AzureFileSystem::Make(options);
    ASSERT_TRUE(fs.ok()) << fs.status();
    const auto status = (*fs)->GetFileInfo("container").status();
    EXPECT_EQ(FFIErrorCodeFromExtendStatus(status, LOON_ARROW_ERROR),
              timeout_ms > 0 ? LOON_TRANSIENT_TIMEOUT : LOON_TRANSIENT_THROTTLING)
        << status;
  }
}

TEST(AzureFileSystem, DataDeadlineCoversContainerMetadataAndMutations) {
  DelayedAzureServer server(DelayEmptyResponse);
  auto options = LoopbackOptions(server, 300);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();

  CheckDataDeadline((*fs)->GetFileInfo("container").status());
  CheckDataDeadline((*fs)->CreateDir("container", false));
  CheckDataDeadline((*fs)->DeleteDir("container"));
}

TEST(AzureFileSystem, DataDeadlineCoversPathMetadataInBothNamespaces) {
  DelayedAzureServer server(DelayEmptyResponse);
  auto options = LoopbackOptions(server, 300);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();

  // Exercise the namespace probe, then the separate Blob and Data Lake metadata paths.
  using Namespace = internal::HierarchicalNamespaceSupport;
  for (const auto support : {Namespace::kUnknown, Namespace::kDisabled, Namespace::kEnabled}) {
    SCOPED_TRACE(static_cast<int>(support));
    TestAzureFileSystem::SetHierarchicalNamespaceSupport(**fs, static_cast<int>(support));
    CheckDataDeadline((*fs)->GetFileInfo("container/blob").status());
  }
}

TEST(AzureFileSystem, DataDeadlineCoversDirectoryOperationsInBothNamespaces) {
  DelayedAzureServer server(DelayEmptyResponse);
  auto options = LoopbackOptions(server, 300);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();

  using Namespace = internal::HierarchicalNamespaceSupport;
  for (const auto support : {Namespace::kDisabled, Namespace::kEnabled}) {
    SCOPED_TRACE(static_cast<int>(support));
    TestAzureFileSystem::SetHierarchicalNamespaceSupport(**fs, static_cast<int>(support));
    FileSelector select;
    select.base_dir = "container/dir";
    CheckDataDeadline((*fs)->GetFileInfo(select).status());
    CheckDataDeadline((*fs)->CreateDir(select.base_dir, false));
    CheckDataDeadline((*fs)->DeleteDirContents(select.base_dir, false));
  }
}

TEST(AzureFileSystem, DataDeadlineCoversListingContinuation) {
  const auto response = [](const std::string& marker) {
    const std::string body =
        "<EnumerationResults><Containers/><NextMarker>" + marker + "</NextMarker></EnumerationResults>";
    return "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/xml\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + body;
  };
  std::atomic<bool> requested_continuation{false};
  DelayedAzureServer server([&](const std::string& request) {
    if (request.find("marker=next") != std::string::npos) {
      requested_continuation = true;
      return std::make_pair(std::string(), response(""));
    }
    return std::make_pair(response("next"), std::string());
  });
  auto options = LoopbackOptions(server, 300);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();

  CheckDataDeadline((*fs)->GetFileInfo(FileSelector{}).status());
  EXPECT_TRUE(requested_continuation);
}

TEST(AzureFileSystem, DataDeadlineCoversAsyncDownloadBody) {
  const std::string headers =
      "HTTP/1.1 206 Partial Content\r\nContent-Length: 2\r\nConnection: close\r\n"
      "Content-Range: bytes 0-1/2\r\nETag: \"test\"\r\n"
      "Last-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\nx-ms-blob-type: BlockBlob\r\n"
      "x-ms-creation-time: Wed, 01 Jan 2025 00:00:00 GMT\r\nx-ms-server-encrypted: true\r\n\r\nx";
  DelayedAzureServer server([&](const auto&) { return std::make_pair(headers, std::string("y")); });
  auto options = LoopbackOptions(server, 300);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();
  FileInfo info("container/blob", FileType::File);
  info.set_size(2);
  const auto file = (*fs)->OpenInputFile(info);
  ASSERT_TRUE(file.ok()) << file.status();
  CheckDataDeadline((*file)->ReadAsync(0, 2).status());
}

TEST(AzureFileSystem, DataDeadlineCoversConditionalPut) {
  std::atomic<int> put_requests{0};
  DelayedAzureServer server([&](const auto& request) {
    if (request.starts_with("PUT ") && request.find("comp=") == std::string::npos) {
      ++put_requests;
    }
    return DelayEmptyResponse(request);
  });
  auto options = LoopbackOptions(server, 300);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();
  TestAzureFileSystem::SetHierarchicalNamespaceSupport(
      **fs, static_cast<int>(internal::HierarchicalNamespaceSupport::kEnabled));

  const auto stream = (*fs)->OpenConditionalOutputStream("container/manifest-1.avro", nullptr);
  ASSERT_TRUE(stream.ok()) << stream.status();
  ASSERT_TRUE((*stream)->Write("avro", 4).ok());
  ASSERT_TRUE((*stream)->Flush().ok());
  EXPECT_EQ(put_requests.load(), 0);
  CheckDataDeadline((*stream)->Close());
  EXPECT_EQ(put_requests.load(), 1);
}

TEST(AzureFileSystem, DataDeadlineCompletesBackgroundUploadWithError) {
  const std::string created =
      "HTTP/1.1 201 Created\r\nContent-Length: 0\r\nConnection: close\r\n"
      "ETag: \"test\"\r\nLast-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\n"
      "x-ms-request-server-encrypted: true\r\n\r\n";
  for (const std::string operation : {"block", "blocklist"}) {
    SCOPED_TRACE(operation);
    DelayedAzureServer server([&](const auto& request) {
      const auto query = "comp=" + operation;
      if (request.find(query + "&") != std::string::npos || request.find(query + " ") != std::string::npos) {
        return std::make_pair(std::string(), created);
      }
      return std::make_pair(created, std::string());
    });
    auto options = LoopbackOptions(server, 300);
    ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
    const auto fs = AzureFileSystem::Make(options);
    ASSERT_TRUE(fs.ok()) << fs.status();
    TestAzureFileSystem::SetHierarchicalNamespaceSupport(
        **fs, static_cast<int>(internal::HierarchicalNamespaceSupport::kEnabled));
    const auto stream = (*fs)->OpenOutputStream("container/blob", nullptr);
    ASSERT_TRUE(stream.ok()) << stream.status();
    ASSERT_TRUE((*stream)->Write("xy", 2).ok());
    const auto result = (*stream)->CloseAsync().status();
    EXPECT_TRUE((*stream)->Abort().ok());
    CheckDataDeadline(result);
  }
}

TEST_F(TestAzureOptions, CredentialFailureReturnsStatusForReadsAndFilesystemOperations) {
  AzureOptions options;
  options.account_name = "synthetic-account";
  ConfigureToken(options, std::make_shared<FailingTokenCredential>());
  const auto filesystem = AzureFileSystem::Make(options);
  ASSERT_TRUE(filesystem.ok()) << filesystem.status();
  const auto fs = filesystem.ValueOrDie();
  const auto opened = fs->OpenInputFile("container/blob");
  ASSERT_TRUE(opened.ok()) << opened.status();
  const auto file = opened.ValueOrDie();
  EXPECT_NO_THROW({
    CheckAuthenticationFailure(file->GetSize().status());
    char out = 0;
    CheckAuthenticationFailure(file->ReadAt(0, 1, &out).status());
    CheckAuthenticationFailure(file->ReadMetadata().status());
    CheckAuthenticationFailure(fs->GetFileInfo("container").status());
    CheckAuthenticationFailure(fs->DeleteDir("container"));
    CheckAuthenticationFailure(fs->Move("container", "other-container"));
    arrow::fs::FileSelector select;
    CheckAuthenticationFailure(fs->GetFileInfo(select).status());
    // Probe unknown, flat and hierarchical namespace operation dispatch.
    for (int hns : {0, 2, 3}) {
      TestAzureFileSystem::SetHierarchicalNamespaceSupport(*fs, hns);
      CheckAuthenticationFailure(fs->GetFileInfo("container/blob").status());
      CheckAuthenticationFailure(fs->CreateDir("container/dir", true));
      CheckAuthenticationFailure(fs->DeleteFile("container/blob"));
      CheckAuthenticationFailure(fs->DeleteDirContents("container", false));
      if (hns != 2)
        CheckAuthenticationFailure(fs->Move("container/a", "container/b"));
      CheckAuthenticationFailure(fs->CopyFile("container/a", "container/b"));
      CheckAuthenticationFailure(fs->OpenOutputStream("container/blob", nullptr).status());
      CheckAuthenticationFailure(fs->OpenAppendStream("container/blob", nullptr).status());
      const auto conditional = fs->OpenConditionalOutputStream("container/blob", nullptr);
      CheckAuthenticationFailure(conditional.ok() ? (*conditional)->Close() : conditional.status());
    }
  });
  ASSERT_TRUE(file->Close().ok());
}

TEST_F(TestAzureOptions, CredentialFailureCompletesAsyncReadWithStatus) {
  AzureOptions options;
  options.account_name = "synthetic-account";
  ConfigureToken(options, std::make_shared<FailingTokenCredential>());
  const auto filesystem = AzureFileSystem::Make(options);
  ASSERT_TRUE(filesystem.ok()) << filesystem.status();
  const auto opened = filesystem.ValueOrDie()->OpenInputFile("container/blob");
  ASSERT_TRUE(opened.ok()) << opened.status();
  const auto file = opened.ValueOrDie();
  // Actual Arrow executor -> Blob SDK -> raw TokenCredential failure. An
  // escaped auth exception terminates the worker instead of completing this Future.
  EXPECT_NO_THROW(CheckAuthenticationFailure(file->ReadAsync(0, 1).result().status()));
  ASSERT_TRUE(file->Close().ok());
}

TEST_F(TestAzureOptions, ExplicitCancellationBeforeDataDeadlineStaysCancelled) {
  class CancelledCredential final : public Azure::Core::Credentials::TokenCredential {
 public:
    CancelledCredential() : TokenCredential("cancelled") {}

    Azure::Core::Credentials::AccessToken GetToken(const Azure::Core::Credentials::TokenRequestContext&,
                                                   const Azure::Core::Context& context) const override {
      auto cancelled = context;
      cancelled.Cancel();
      cancelled.ThrowIfCancelled();
      return {};
    }
  };

  AzureOptions options;
  options.account_name = "synthetic-account";
  options.request_timeout_ms = 60000;
  ConfigureToken(options, std::make_shared<CancelledCredential>());
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();
  const auto status = (*fs)->GetFileInfo("container").status();
  EXPECT_TRUE(status.IsCancelled()) << status;
  EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(status), nullptr);
}

TEST(AzureFileSystem, ForceFlatNamespaceNeverCallsDfsEndpoint) {
  // A storage firewall that only admits the Blob endpoint rejects every DFS request.
  std::atomic<int> dfs_requests{0};
  DelayedAzureServer server([&dfs_requests](const std::string& line) -> std::pair<std::string, std::string> {
    if (line.find("action=getAccessControl") != std::string::npos) {
      ++dfs_requests;
      return {
          "HTTP/1.1 403 This request is not authorized to perform this operation.\r\n"
          "x-ms-error-code: AuthorizationFailure\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
          {}};
    }
    return {
        "HTTP/1.1 404 The specified container does not exist.\r\n"
        "x-ms-error-code: ContainerNotFound\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        {}};
  });

  for (const bool force_flat : {false, true}) {
    SCOPED_TRACE(force_flat);
    dfs_requests = 0;
    auto options = LoopbackOptions(server, 5000);
    options.force_flat_namespace = force_flat;
    ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
    const auto fs = AzureFileSystem::Make(options);
    ASSERT_TRUE(fs.ok()) << fs.status();

    const auto info = (*fs)->GetFileInfo("container/blob");
    if (force_flat) {
      ASSERT_TRUE(info.ok()) << info.status();
      EXPECT_EQ(info->type(), arrow::fs::FileType::NotFound);
      EXPECT_EQ(dfs_requests.load(), 0);
    } else {
      EXPECT_FALSE(info.ok());
      EXPECT_EQ(dfs_requests.load(), 1);
    }
  }
}

TEST_F(TestAzureOptions, FromUriBlobStorage) {
  AzureOptions default_options;
  std::string path;
  auto result = AzureOptions::FromUri("abfs://account.blob.core.windows.net/container/dir/blob", &path);
  ASSERT_TRUE(result.ok());
  auto options = result.ValueOrDie();
  EXPECT_EQ(options.account_name, "account");
  EXPECT_EQ(options.blob_storage_authority, default_options.blob_storage_authority);
  EXPECT_EQ(options.dfs_storage_authority, default_options.dfs_storage_authority);
  EXPECT_EQ(options.blob_storage_scheme, default_options.blob_storage_scheme);
  EXPECT_EQ(options.dfs_storage_scheme, default_options.dfs_storage_scheme);
  EXPECT_EQ(path, "container/dir/blob");
  EXPECT_EQ(options.background_writes, true);
}

TEST_F(TestAzureOptions, FromUriDfsStorage) {
  AzureOptions default_options;
  std::string path;
  auto result = AzureOptions::FromUri("abfs://file_system@account.dfs.core.windows.net/dir/file", &path);
  ASSERT_TRUE(result.ok());
  auto options = result.ValueOrDie();
  EXPECT_EQ(options.account_name, "account");
  EXPECT_EQ(options.blob_storage_authority, default_options.blob_storage_authority);
  EXPECT_EQ(options.dfs_storage_authority, default_options.dfs_storage_authority);
  EXPECT_EQ(path, "file_system/dir/file");
  EXPECT_EQ(options.background_writes, true);
}

TEST_F(TestAzureOptions, FromUriAbfs) {
  std::string path;
  auto result = AzureOptions::FromUri("abfs://account@127.0.0.1:10000/container/dir/blob", &path);
  ASSERT_TRUE(result.ok());
  auto options = result.ValueOrDie();
  EXPECT_EQ(options.account_name, "account");
  EXPECT_EQ(options.blob_storage_authority, "127.0.0.1:10000");
  EXPECT_EQ(options.dfs_storage_authority, "127.0.0.1:10000");
  EXPECT_EQ(options.blob_storage_scheme, "https");
  EXPECT_EQ(options.dfs_storage_scheme, "https");
  EXPECT_EQ(path, "container/dir/blob");
}

TEST_F(TestAzureOptions, FromUriAbfss) {
  std::string path;
  auto result = AzureOptions::FromUri("abfss://account@127.0.0.1:10000/container/dir/blob", &path);
  ASSERT_TRUE(result.ok());
  auto options = result.ValueOrDie();
  EXPECT_EQ(options.account_name, "account");
  EXPECT_EQ(options.blob_storage_authority, "127.0.0.1:10000");
  EXPECT_EQ(options.blob_storage_scheme, "https");
  EXPECT_EQ(path, "container/dir/blob");
}

TEST_F(TestAzureOptions, FromUriEnableTls) {
  std::string path;
  auto result = AzureOptions::FromUri("abfs://account@127.0.0.1:10000/container/dir/blob?enable_tls=false", &path);
  ASSERT_TRUE(result.ok());
  auto options = result.ValueOrDie();
  EXPECT_EQ(options.blob_storage_scheme, "http");
  EXPECT_EQ(options.dfs_storage_scheme, "http");
  EXPECT_EQ(path, "container/dir/blob");
}

TEST_F(TestAzureOptions, FromUriDisableBackgroundWrites) {
  std::string path;
  auto result = AzureOptions::FromUri("abfs://account@127.0.0.1:10000/container?background_writes=false", &path);
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.ValueOrDie().background_writes, false);
}

TEST_F(TestAzureOptions, FromUriCredentialDefault) {
  auto result =
      AzureOptions::FromUri("abfs://account.blob.core.windows.net/container?credential_kind=default", nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialAnonymous) {
  auto result =
      AzureOptions::FromUri("abfs://account.blob.core.windows.net/container?credential_kind=anonymous", nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialClientSecret) {
  auto result = AzureOptions::FromUri(
      "abfs://account.blob.core.windows.net/container?"
      "tenant_id=t&client_id=c&client_secret=s",
      nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialManagedIdentity) {
  auto result = AzureOptions::FromUri("abfs://account.blob.core.windows.net/container?client_id=c", nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialCLI) {
  auto result = AzureOptions::FromUri("abfs://account.blob.core.windows.net/container?credential_kind=cli", nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialWorkloadIdentity) {
  auto result = AzureOptions::FromUri(
      "abfs://account.blob.core.windows.net/container?credential_kind=workload_identity", nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialEnvironment) {
  auto result =
      AzureOptions::FromUri("abfs://account.blob.core.windows.net/container?credential_kind=environment", nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialSASToken) {
  const std::string sas_token =
      "?se=2024-12-12T18:57:47Z&sig=pAs7qEBdI6sjUhqX1nrhNAKsTY%2B1SqLxPK%"
      "2BbAxLiopw%3D&sp=racwdxylti&spr=https,http&sr=c&sv=2024-08-04";
  auto result = AzureOptions::FromUri("abfs://file_system@account.dfs.core.windows.net/" + sas_token, nullptr);
  ASSERT_TRUE(result.ok());
}

TEST_F(TestAzureOptions, FromUriCredentialInvalid) {
  auto result = AzureOptions::FromUri(
      "abfs://file_system@account.dfs.core.windows.net/dir/file?"
      "credential_kind=invalid",
      nullptr);
  ASSERT_FALSE(result.ok());
}

TEST_F(TestAzureOptions, FromUriBlobStorageAuthority) {
  auto result = AzureOptions::FromUri(
      "abfs://account.blob.core.windows.net/container?"
      "blob_storage_authority=.blob.local",
      nullptr);
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.ValueOrDie().blob_storage_authority, ".blob.local");
}

TEST_F(TestAzureOptions, FromUriDfsStorageAuthority) {
  auto result = AzureOptions::FromUri(
      "abfs://file_system@account.dfs.core.windows.net/dir?"
      "dfs_storage_authority=.dfs.local",
      nullptr);
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.ValueOrDie().dfs_storage_authority, ".dfs.local");
}

TEST_F(TestAzureOptions, FromUriInvalidQueryParameter) {
  auto result = AzureOptions::FromUri("abfs://file_system@account.dfs.core.windows.net/dir?unknown=invalid", nullptr);
  ASSERT_FALSE(result.ok());
}

TEST_F(TestAzureOptions, MakeBlobServiceClientInvalidAccountName) {
  AzureOptions options;
  ASSERT_FALSE(options.MakeBlobServiceClient().ok());
}

TEST_F(TestAzureOptions, MakeBlobServiceClientInvalidBlobStorageScheme) {
  AzureOptions options;
  options.account_name = "user";
  options.blob_storage_scheme = "abfs";
  ASSERT_FALSE(options.MakeBlobServiceClient().ok());
}

TEST_F(TestAzureOptions, MakeDataLakeServiceClientInvalidAccountName) {
  AzureOptions options;
  ASSERT_FALSE(options.MakeDataLakeServiceClient().ok());
}

TEST_F(TestAzureOptions, MakeDataLakeServiceClientInvalidDfsStorageScheme) {
  AzureOptions options;
  options.account_name = "user";
  options.dfs_storage_scheme = "abfs";
  ASSERT_FALSE(options.MakeDataLakeServiceClient().ok());
}

}  // namespace milvus_storage::fs
