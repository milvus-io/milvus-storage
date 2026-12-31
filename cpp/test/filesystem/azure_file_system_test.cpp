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
#include <new>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <optional>
#include <stdexcept>
#include <arrow/memory_pool.h>
#include <arrow/result.h>
#include <arrow/util/future.h>
#include <arrow/util/thread_pool.h>
#include <arrow/util/io_util.h>
#include <azure/core/http/http.hpp>
#include <azure/core/url.hpp>
#include <azure/storage/blobs.hpp>
#include <azure/storage/files/datalake.hpp>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/azure/azurefs.h"
#include "milvus-storage/filesystem/azure/azurefs_internal.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"

namespace milvus_storage::fs {

class TestAzureOptions : public ::testing::Test {
  protected:
  static void ConfigureToken(AzureOptions& options,
                             std::shared_ptr<Azure::Core::Credentials::TokenCredential> credential) {
    options.token_credential_ = std::move(credential);
  }

  static Result<std::shared_ptr<AzureFileSystem>> MakeBlobLookupFilesystem(AzureOptions options,
                                                                           bool workload_identity = true,
                                                                           bool force_flat = true) {
    options.force_flat_namespace = force_flat;
    ARROW_RETURN_NOT_OK(options.ConfigureAnonymousCredential());
    ARROW_ASSIGN_OR_RAISE(auto fs, AzureFileSystem::Make(options));
    if (workload_identity) {
      // The SDK refuses bearer credentials over loopback HTTP. Keep the anonymous
      // transport and select the credential policy on the test filesystem only.
      auto& policy = const_cast<AzureOptions&>(fs->options());
      policy.credential_kind_ = AzureOptions::CredentialKind::kWorkloadIdentity;
    }
    return fs;
  }

  using TokenCallback = std::function<Azure::Core::Credentials::AccessToken()>;

  static AzureOptions WithCredentialError(TokenCallback error) {
    class FailingCredential final : public Azure::Core::Credentials::TokenCredential {
   public:
      explicit FailingCredential(TokenCallback error) : TokenCredential("test"), error_(std::move(error)) {}
      Azure::Core::Credentials::AccessToken GetToken(const Azure::Core::Credentials::TokenRequestContext&,
                                                     const Azure::Core::Context&) const override {
        return error_();
      }

   private:
      const TokenCallback error_;
    };
    AzureOptions options;
    options.account_name = "account";
    options.token_credential_ = std::make_shared<FailingCredential>(std::move(error));
    return options;
  }
};

class AzureErrorRequestIdTest : public TestAzureOptions {
  protected:
  static Status ReadWithError(TokenCallback error) {
    ARROW_ASSIGN_OR_RAISE(const auto fs, AzureFileSystem::Make(WithCredentialError(std::move(error))));
    ARROW_ASSIGN_OR_RAISE(const auto file, fs->OpenInputFile("container/blob"));
    uint8_t out = 0;
    return file->ReadAt(0, 1, &out).status();
  }
};

TEST_F(AzureErrorRequestIdTest, SDKRequestId) {
  const auto status = ReadWithError([]() -> Azure::Core::Credentials::AccessToken {
    auto response = std::make_unique<Azure::Core::Http::RawResponse>(1, 1, Azure::Core::Http::HttpStatusCode::Forbidden,
                                                                     "Forbidden");
    response->SetHeader("x-ms-request-id", "header-request-id");
    response->SetHeader("authorization", "must-not-be-logged");
    Azure::Core::RequestFailedException exception(response);
    exception.RequestId = "sdk-request-id";
    exception.ErrorCode = "AuthorizationFailure";
    throw exception;
  });
  EXPECT_TRUE(status.IsIOError());
  EXPECT_NE(status.message().find("request_id:sdk-request-id"), std::string::npos);
  EXPECT_EQ(status.message().find("header-request-id"), std::string::npos);
  EXPECT_EQ(status.message().find("must-not-be-logged"), std::string::npos);
  const auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr);
  EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorAccessDenied);
  EXPECT_NE(detail->extra_info().find("request_id:sdk-request-id"), std::string::npos);
}

TEST_F(AzureErrorRequestIdTest, ResponseHeadersForClassifiedAndUnclassifiedErrors) {
  for (const auto http_status :
       {Azure::Core::Http::HttpStatusCode::NotFound, Azure::Core::Http::HttpStatusCode::BadRequest}) {
    SCOPED_TRACE(static_cast<int>(http_status));
    const auto status = ReadWithError([http_status]() -> Azure::Core::Credentials::AccessToken {
      auto response = std::make_unique<Azure::Core::Http::RawResponse>(1, 1, http_status, "error");
      response->SetHeader("X-Ms-Request-Id", "azure-header-request-id");
      response->SetHeader("x-ms-client-request-id", "client-id-not-server-id");
      Azure::Core::RequestFailedException exception(response);
      // Exercise the fallback independently of SDK header marshalling.
      exception.RequestId.clear();
      throw exception;
    });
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

TEST_F(AzureErrorRequestIdTest, MappedNotFoundPreservesErrno) {
  const auto options = WithCredentialError([]() -> Azure::Core::Credentials::AccessToken {
    auto response = std::make_unique<Azure::Core::Http::RawResponse>(1, 1, Azure::Core::Http::HttpStatusCode::NotFound,
                                                                     "Not Found");
    response->SetHeader("x-ms-request-id", "head-blob-request-id");
    throw Azure::Core::RequestFailedException(response);
  });
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();
  const auto file = (*fs)->OpenInputFile("container/blob");
  ASSERT_TRUE(file.ok()) << file.status();
  const auto status = (*file)->GetSize().status();
  EXPECT_TRUE(status.IsIOError());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
  EXPECT_EQ(status.message(), "Path does not exist 'container/blob' [request_id:head-blob-request-id]");
}

TEST_F(AzureErrorRequestIdTest, MissingRequestId) {
  const auto status = ReadWithError([]() -> Azure::Core::Credentials::AccessToken {
    throw Azure::Core::RequestFailedException("client setup failed");
  });
  EXPECT_TRUE(status.IsIOError());
  EXPECT_NE(status.message().find("client setup failed"), std::string::npos);
  EXPECT_EQ(status.message().find("request_id:"), std::string::npos);
  EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(status), nullptr);
}

TEST_F(AzureErrorRequestIdTest, TransportErrorWithoutResponse) {
  const auto status = ReadWithError([]() -> Azure::Core::Credentials::AccessToken {
    throw Azure::Core::Http::TransportException("connection refused");
  });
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

TEST(AzureFileSystem, InvalidSharedKeyConfigurationPreservesPreviousCredential) {
  AzureOptions options;
  ASSERT_TRUE(options.ConfigureCLICredential().ok());
  const auto previous_options = options;

  const auto status = options.ConfigureAccountKeyCredential("account_key");
  ASSERT_TRUE(status.IsInvalid()) << status;
  EXPECT_TRUE(options.Equals(previous_options));
}

TEST(AzureFileSystem, InvalidSASConfigurationPreservesPreviousCredential) {
  AzureOptions options;
  ASSERT_TRUE(options.ConfigureCLICredential().ok());
  const auto previous_options = options;

  const auto status = options.ConfigureSASCredential("?sig=test-sas-secret");
  ASSERT_TRUE(status.IsInvalid()) << status;
  EXPECT_TRUE(options.Equals(previous_options));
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

TEST(AzureFileSystem, KnownSizeInputExposesNonBlockingRandomAccess) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  auto fs_result = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs_result.ok()) << fs_result.status().ToString();
  auto azure_fs = fs_result.ValueOrDie();

  arrow::fs::FileInfo info("container/file", arrow::fs::FileType::File);
  info.set_size(42);
  auto file_result = azure_fs->OpenInputFile(info);
  ASSERT_TRUE(file_result.ok()) << file_result.status().ToString();
  auto file = file_result.ValueOrDie();
  auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  auto size_result = async_file->GetSizeAsync().result();
  ASSERT_TRUE(size_result.ok()) << size_result.status().ToString();
  EXPECT_EQ(size_result.ValueOrDie(), 42);

  auto stream_result = azure_fs->OpenInputStream(info);
  ASSERT_TRUE(stream_result.ok()) << stream_result.status().ToString();
  auto stream = stream_result.ValueOrDie();
  EXPECT_NE(dynamic_cast<NonBlockingRandomAccessFile*>(stream.get()), nullptr);
}

namespace {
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

class TestAzureFileSystem : public ::testing::Test {
  public:
  static void SetHierarchicalNamespaceSupport(AzureFileSystem& fs, int support) {
    fs.ForceCachedHierarchicalNamespaceSupport(support);
  }

  protected:
  void SetUp() override {
    AzureOptions options;
    options.account_name = "dummy-account-name";
    options.blob_storage_scheme = "http";
    options.dfs_storage_scheme = "http";
    ASSERT_TRUE(options.ConfigureManagedIdentityCredential().ok());
    auto pool_result = arrow::internal::ThreadPool::Make(1);
    ASSERT_TRUE(pool_result.ok());
    pool_ = pool_result.ValueOrDie();
    auto fs_result = AzureFileSystem::Make(options, io::IOContext(pool_.get()));
    ASSERT_TRUE(fs_result.ok()) << fs_result.status();
    fs_ = fs_result.ValueOrDie();
  }

  void SetHnsSupport(internal::HierarchicalNamespaceSupport support) {
    fs_->ForceCachedHierarchicalNamespaceSupport(static_cast<int>(support));
  }

  std::shared_ptr<arrow::internal::ThreadPool> pool_;
  std::shared_ptr<AzureFileSystem> fs_;
};

// Exercise the real SDK response parser without an Azure account. Missing a
// required success header makes it throw std::out_of_range, not StorageException.
class AzureUploadServer {
  public:
  explicit AzureUploadServer(std::string failing_query)
      : acceptor_(context_, {boost::asio::ip::make_address_v4("127.0.0.1"), 0}),
        failing_query_(std::move(failing_query)) {
    Accept();
    worker_ = std::thread([this] { context_.run(); });
  }

  ~AzureUploadServer() {
    context_.stop();
    worker_.join();
  }

  std::string authority() const { return "127.0.0.1:" + std::to_string(acceptor_.local_endpoint().port()); }

  private:
  struct Session {
    explicit Session(boost::asio::ip::tcp::socket socket) : socket(std::move(socket)) {}
    boost::asio::ip::tcp::socket socket;
    boost::beast::flat_buffer buffer;
    boost::beast::http::request_parser<boost::beast::http::string_body> parser;
  };

  void Accept() {
    acceptor_.async_accept([this](const boost::system::error_code& error, boost::asio::ip::tcp::socket socket) {
      if (error) {
        return;
      }
      auto session = std::make_shared<Session>(std::move(socket));
      // Keep reads asynchronous so a failed test cannot block server shutdown.
      boost::beast::http::async_read_header(
          session->socket, session->buffer, session->parser,
          [this, session](const boost::system::error_code& error, size_t) {
            ASSERT_FALSE(error) << error.message();
            if (session->parser.get()[boost::beast::http::field::expect] == "100-continue") {
              boost::beast::http::response<boost::beast::http::empty_body> interim(
                  boost::beast::http::status::continue_, 11);
              boost::system::error_code write_error;
              boost::beast::http::write(session->socket, interim, write_error);
              ASSERT_FALSE(write_error) << write_error.message();
            }
            boost::beast::http::async_read(
                session->socket, session->buffer, session->parser,
                [this, session](const boost::system::error_code& error, size_t) {
                  ASSERT_FALSE(error) << error.message();
                  const auto& request = session->parser.get();
                  boost::beast::http::response<boost::beast::http::empty_body> response(
                      boost::beast::http::status::created, request.version());
                  response.set(boost::beast::http::field::etag, "\"test-etag\"");
                  response.set(boost::beast::http::field::last_modified, "Tue, 15 Sep 2026 00:00:00 GMT");
                  const auto query =
                      Azure::Core::Url("http://localhost" + std::string(request.target())).GetQueryParameters();
                  const auto comp = query.find("comp");
                  if (comp == query.end() || comp->second != failing_query_) {
                    response.set("x-ms-request-server-encrypted", "true");
                  }
                  response.keep_alive(false);
                  response.prepare_payload();
                  boost::system::error_code write_error;
                  boost::beast::http::write(session->socket, response, write_error);
                  EXPECT_FALSE(write_error) << write_error.message();
                });
          });
      Accept();
    });
  }

  boost::asio::io_context context_;
  boost::asio::ip::tcp::acceptor acceptor_;
  const std::string failing_query_;
  std::thread worker_;
};

TEST_F(TestAzureFileSystem, SynchronousReadsConvertAuthenticationExceptions) {
  auto file_result = fs_->OpenInputFile("container/file");
  ASSERT_TRUE(file_result.ok()) << file_result.status();
  const auto file = file_result.ValueOrDie();
  uint8_t out = 0;
  EXPECT_NO_THROW(CheckAuthenticationFailure(file->ReadAt(0, 1, &out).status()));
  EXPECT_NO_THROW(CheckAuthenticationFailure(file->GetSize().status()));
  EXPECT_NO_THROW(CheckAuthenticationFailure(file->ReadMetadata().status()));
}

TEST_F(TestAzureFileSystem, AsyncReadCompletesWithAuthenticationError) {
  arrow::fs::FileInfo info("container/file", arrow::fs::FileType::File);
  info.set_size(1);
  auto file_result = fs_->OpenInputFile(info);
  ASSERT_TRUE(file_result.ok()) << file_result.status();
  const auto file = file_result.ValueOrDie();
  auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  uint8_t out = 0;
  const auto future = async_file->ReadAtAsyncInto(0, 1, &out);
  auto callback_done = arrow::Future<>::Make();
  future.AddCallback(
      [callback_done](const arrow::Result<int64_t>& result) mutable { callback_done.MarkFinished(result.status()); });
  ASSERT_TRUE(callback_done.Wait(5.0));
  CheckAuthenticationFailure(callback_done.status());
}

TEST_F(TestAzureOptions, ParquetFooterUsesConfiguredMemoryPool) {
  arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
  std::atomic<int64_t> first_read_bytes{-1};
  const auto options = WithCredentialError([&]() -> Azure::Core::Credentials::AccessToken {
    // Capture the hinted footer allocation before Parquet can retry via ReadAt.
    int64_t unset = -1;
    first_read_bytes.compare_exchange_strong(unset, pool.bytes_allocated());
    throw Azure::Core::Credentials::AuthenticationException("synthetic failure");
  });
  const auto fs = AzureFileSystem::Make(options, io::IOContext(&pool));
  ASSERT_TRUE(fs.ok()) << fs.status();
  constexpr int64_t kFooterSize = 4096;
  parquet::ParquetFormatReader reader(*fs, "container/file", std::make_shared<const api::Properties>(), {}, nullptr,
                                      8192, kFooterSize);
  EXPECT_FALSE(reader.open().ok());
  EXPECT_GE(first_read_bytes.load(), kFooterSize);
}

TEST_F(TestAzureFileSystem, AsyncGetSizeCompletesWithAuthenticationError) {
  auto file_result = fs_->OpenInputFile("container/file");
  ASSERT_TRUE(file_result.ok()) << file_result.status();
  const auto file = file_result.ValueOrDie();
  auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  const auto future = async_file->GetSizeAsync();
  ASSERT_TRUE(future.Wait(5.0));
  CheckAuthenticationFailure(future.status());
}

TEST_F(TestAzureFileSystem, FilesystemOperationsConvertAuthenticationExceptions) {
  for (const auto hns :
       {internal::HierarchicalNamespaceSupport::kDisabled, internal::HierarchicalNamespaceSupport::kEnabled}) {
    SetHnsSupport(hns);
    SCOPED_TRACE(static_cast<int>(hns));
    FileSelector selector;
    selector.base_dir = "container/dir";
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->GetFileInfo("container").status()));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->GetFileInfo("container/file").status()));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->GetFileInfo(selector).status()));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->CreateDir("container/dir", true)));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->DeleteFile("container/file")));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->DeleteDir("container/dir")));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->DeleteDirContents("container/dir", false)));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->CopyFile("container/file", "container/copy")));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->OpenOutputStream("container/file").status()));
    EXPECT_NO_THROW(CheckAuthenticationFailure(fs_->OpenAppendStream("container/file").status()));
    EXPECT_NO_THROW({
      const auto conditional = fs_->OpenConditionalOutputStream("container/file", nullptr);
      CheckAuthenticationFailure(conditional.ok() ? (*conditional)->Close() : conditional.status());
    });
  }
}

TEST_F(TestAzureFileSystem, AsyncUploadCountsEachFailedSdkOperationOnce) {
  struct Case {
    const char* failing_query;
    int64_t failed_count;
    int64_t write_bytes;
    int64_t failed_count_after_flush;
  };
  const Case cases[] = {{"block", 1, 0, 1}, {"blocklist", 1, 1, 2}, {"none", 0, 1, 0}};
  for (const auto& c : cases) {
    SCOPED_TRACE(c.failing_query);
    AzureUploadServer server(c.failing_query);
    AzureOptions options;
    options.account_name = "account";
    options.blob_storage_scheme = "http";
    options.blob_storage_authority = server.authority();
    options.background_writes = true;
    ASSERT_TRUE(options.ConfigureSASCredential("?sig=test-sas-secret").ok());
    auto fs_result = AzureFileSystem::Make(options, io::IOContext(pool_.get()));
    ASSERT_TRUE(fs_result.ok());
    fs_ = fs_result.ValueOrDie();
    SetHnsSupport(internal::HierarchicalNamespaceSupport::kEnabled);
    auto stream_result = fs_->OpenOutputStreamWithUploadSize("container/file", nullptr, 1);
    ASSERT_TRUE(stream_result.ok()) << stream_result.status();
    const auto stream = stream_result.ValueOrDie();
    const auto metrics_result = fs_->GetMetrics(kOriginMetricsSource);
    ASSERT_TRUE(metrics_result.ok()) << metrics_result.status();
    const auto metrics = metrics_result.ValueOrDie();
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metrics->GetFailedCount(), 0);
    ASSERT_TRUE(stream->Write("x", 1).ok());
    const auto closed = stream->CloseAsync();
    ASSERT_TRUE(closed.Wait(5.0)) << "Failed upload left its completion pending";
    EXPECT_EQ(metrics->GetFailedCount(), c.failed_count);
    EXPECT_EQ(metrics->GetWriteCount(), 1);
    EXPECT_EQ(metrics->GetWriteBytes(), c.write_bytes);
    if (c.failed_count != 0) {
      EXPECT_TRUE(closed.status().IsUnknownError()) << closed.status();
      EXPECT_NE(closed.status().message().find(std::string(c.failing_query) == "block" ? "StageBlock failed"
                                                                                       : "CommitBlockList failed"),
                std::string::npos)
          << closed.status();
      EXPECT_NE(closed.status().message().find("Unexpected exception:"), std::string::npos) << closed.status();
      EXPECT_NE(closed.status().message().find("/account/container/file"), std::string::npos) << closed.status();
      EXPECT_EQ(closed.status().message().find("test-sas-secret"), std::string::npos);
      EXPECT_NE(closed.status().message().find(std::string(c.failing_query) == "block" ? "bytes=1" : "block_count=1"),
                std::string::npos)
          << closed.status();
      // A failed block only propagates its status. A failed commit is attempted again.
      EXPECT_FALSE(stream->Flush().ok());
      EXPECT_EQ(metrics->GetFailedCount(), c.failed_count_after_flush);
    } else {
      EXPECT_TRUE(closed.status().ok()) << closed.status();
    }
    ASSERT_TRUE(stream->Abort().ok());
    EXPECT_EQ(metrics->GetFailedCount(), c.failed_count_after_flush);
  }
}

TEST_F(TestAzureFileSystem, FailedUploadInitializationCountsOnce) {
  SetHnsSupport(internal::HierarchicalNamespaceSupport::kEnabled);
  const auto metrics_result = fs_->GetMetrics(kOriginMetricsSource);
  ASSERT_TRUE(metrics_result.ok()) << metrics_result.status();
  const auto metrics = metrics_result.ValueOrDie();
  ASSERT_NE(metrics, nullptr);
  for (const bool conditional : {false, true}) {
    SCOPED_TRACE(conditional);
    metrics->Reset();
    const auto result = conditional ? fs_->OpenConditionalOutputStream("container/file", nullptr)
                                    : fs_->OpenOutputStream("container/file");
    if (conditional) {
      // A conditional write sends its single Put Blob only at close.
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_EQ(metrics->GetFailedCount(), 0);
      CheckAuthenticationFailure((*result)->Close());
    } else {
      ASSERT_FALSE(result.ok());
      CheckAuthenticationFailure(result.status());
    }
    EXPECT_EQ(metrics->GetFailedCount(), 1);
    EXPECT_EQ(metrics->GetMultiPartUploadCreated(), conditional ? 0 : 1);
    EXPECT_EQ(metrics->GetWriteBytes(), 0);
  }
}

TEST(AzureFileSystem, InvalidEndpointPortsReturnErrors) {
  AzureOptions options;
  options.account_name = "account";
  options.blob_storage_authority = "127.0.0.1:65536";
  options.dfs_storage_authority = "127.0.0.1:65536";
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  EXPECT_NO_THROW(EXPECT_NE(options.MakeBlobServiceClient().status().message().find("port number is out of range"),
                            std::string::npos));
  EXPECT_NO_THROW(EXPECT_NE(options.MakeDataLakeServiceClient().status().message().find("port number is out of range"),
                            std::string::npos));
  EXPECT_NO_THROW(EXPECT_NE(AzureFileSystem::Make(options).status().message().find("port number is out of range"),
                            std::string::npos));
}

TEST(AzureFileSystem, InitializeWithClientSecretCredential) {
  AzureOptions options;
  options.account_name = "dummy-account-name";
  ASSERT_TRUE(options.ConfigureClientSecretCredential("tenant_id", "client_id", "client_secret").ok());
  ASSERT_TRUE(AzureFileSystem::Make(options).ok());
}

TEST(AzureFileSystem, CredentialFailurePreservesStateAndOriginalError) {
  AzureOptions options;
  options.account_name = "diagnostic-account";
  ASSERT_TRUE(options.ConfigureCLICredential().ok());
  const auto previous_options = options;
  const auto previous_authority = arrow::internal::GetEnvVar("AZURE_AUTHORITY_HOST");
  ASSERT_TRUE(arrow::internal::SetEnvVar("AZURE_AUTHORITY_HOST", "https://127.0.0.1:65536").ok());
  Status status;
  EXPECT_NO_THROW(status = options.ConfigureClientSecretCredential("diagnostic-tenant", "diagnostic-client",
                                                                   "do-not-log-this-secret"));
  const auto restored = previous_authority.ok()
                            ? arrow::internal::SetEnvVar("AZURE_AUTHORITY_HOST", previous_authority.ValueOrDie())
                            : arrow::internal::DelEnvVar("AZURE_AUTHORITY_HOST");
  ASSERT_TRUE(restored.ok()) << restored;
  ASSERT_FALSE(status.ok());
  EXPECT_TRUE(options.Equals(previous_options));
  for (const auto* context :
       {"diagnostic-account", "diagnostic-tenant", "diagnostic-client", "port number is out of range"}) {
    EXPECT_NE(status.message().find(context), std::string::npos) << status;
  }
  EXPECT_EQ(status.message().find("do-not-log-this-secret"), std::string::npos);
  RecordProperty("diagnostic", status.ToString());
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
}  // namespace

TEST_F(TestAzureFileSystem, QueuedAsyncReadsSurviveClose) {
  DelayedAzureServer server([](const std::string& request) {
    const bool head = request.starts_with("HEAD ");
    std::string response =
        head ? "HTTP/1.1 200 OK\r\n" : "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-1/2\r\n";
    response +=
        "Content-Length: 2\r\nConnection: close\r\nETag: \"test\"\r\n"
        "Last-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\nx-ms-blob-type: BlockBlob\r\n"
        "x-ms-creation-time: Wed, 01 Jan 2025 00:00:00 GMT\r\nx-ms-server-encrypted: true\r\n\r\n";
    if (!head) {
      response += "xy";
    }
    return std::make_pair(std::move(response), std::string{});
  });
  auto options = LoopbackOptions(server, 5000);
  ASSERT_TRUE(options.ConfigureAnonymousCredential().ok());
  const auto fs = AzureFileSystem::Make(options, io::IOContext(pool_.get()));
  ASSERT_TRUE(fs.ok()) << fs.status();
  auto opened = (*fs)->OpenInputFile("container/blob");
  ASSERT_TRUE(opened.ok()) << opened.status();
  auto file = std::move(opened).ValueOrDie();
  auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);

  // Hold the only IO worker until the file is closed and the caller releases it.
  auto gate = arrow::Future<>::Make();
  ASSERT_TRUE(pool_->Spawn([gate] { gate.Wait(5.0); }).ok());
  uint8_t out[2] = {};
  const auto size = async_file->GetSizeAsync();
  const auto read = async_file->ReadAtAsyncInto(0, sizeof(out), out);
  EXPECT_TRUE(file->Close().ok());
  EXPECT_FALSE(size.is_finished());
  EXPECT_FALSE(read.is_finished());
  EXPECT_TRUE(async_file->GetSizeAsync().status().IsInvalid());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(0, sizeof(out), out).status().IsInvalid());
  file.reset();
  gate.MarkFinished();
  pool_->WaitForIdle();

  ASSERT_TRUE(size.status().ok()) << size.status();
  ASSERT_TRUE(read.status().ok()) << read.status();
  EXPECT_EQ(*size.result(), 2);
  EXPECT_EQ(*read.result(), 2);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(out), sizeof(out)), "xy");
}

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

TEST_F(TestAzureOptions, AllocationFailureReturnsOutOfMemory) {
  const std::bad_alloc failure;
  const auto options = WithCredentialError([&failure]() -> Azure::Core::Credentials::AccessToken { throw failure; });
  const auto fs = AzureFileSystem::Make(options);
  ASSERT_TRUE(fs.ok()) << fs.status();
  const auto file = (*fs)->OpenInputFile("container/blob");
  ASSERT_TRUE(file.ok()) << file.status();
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file->get());
  ASSERT_NE(async_file, nullptr);

  uint8_t out = 0;
  for (const auto& status : {async_file->GetSizeAsync().status(), async_file->ReadAtAsyncInto(0, 1, &out).status(),
                             (*fs)->GetFileInfo("container/blob").status()}) {
    EXPECT_TRUE(status.IsOutOfMemory()) << status;
    EXPECT_EQ(status.message(), failure.what());
  }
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

namespace {

std::string BlobListResponse(const std::string& name = {}) {
  std::string body =
      "<?xml version=\"1.0\" encoding=\"utf-8\"?><EnumerationResults ContainerName=\"container\"><Blobs>";
  if (!name.empty()) {
    body += "<Blob><Name>" + name +
            "</Name><Properties><Last-Modified>Wed, 01 Jan 2025 00:00:00 GMT</Last-Modified>"
            "<Content-Length>42</Content-Length><BlobType>BlockBlob</BlobType></Properties></Blob>";
  }
  body += "</Blobs><NextMarker /></EnumerationResults>";
  return "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: " + std::to_string(body.size()) +
         "\r\nConnection: close\r\n\r\n" + body;
}

std::string BlobPermissionDenied(int request_id, const std::string& code = "AuthorizationPermissionMismatch") {
  return "HTTP/1.1 403 Forbidden\r\nx-ms-error-code: " + code + "\r\nx-ms-request-id: denied-" +
         std::to_string(request_id) + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
}

}  // namespace

TEST_F(TestAzureOptions, FlatBlobLookupRetriesOnlyTheDeniedList) {
  for (const bool trailing_slash : {false, true}) {
    SCOPED_TRACE(trailing_slash);
    std::atomic<int> lookups{0};
    std::atomic<int> probes{0};
    DelayedAzureServer server([&](const std::string& line) {
      EXPECT_TRUE(line.starts_with("GET "));
      EXPECT_NE(line.find("comp=list"), std::string::npos);
      if (line.find("delimiter=") != std::string::npos) {
        ++lookups;
        if (trailing_slash) {
          return std::make_pair(BlobListResponse("blob.txt"), std::string());
        }
      } else {
        ++probes;
        EXPECT_NE(Azure::Core::Url::Decode(line).find("prefix=blob/"), std::string::npos);
      }
      const auto count = trailing_slash ? probes.load() : lookups.load();
      return std::make_pair(
          count == 1 ? BlobPermissionDenied(count) : BlobListResponse(trailing_slash ? "blob/child" : "blob"),
          std::string());
    });
    const auto fs = MakeBlobLookupFilesystem(LoopbackOptions(server, 5000));
    ASSERT_TRUE(fs.ok()) << fs.status();
    const auto info = (*fs)->GetFileInfo("container/blob");
    ASSERT_TRUE(info.ok()) << info.status();
    EXPECT_EQ(info->type(), trailing_slash ? FileType::Directory : FileType::File);
    EXPECT_EQ(lookups.load(), trailing_slash ? 1 : 2);
    EXPECT_EQ(probes.load(), trailing_slash ? 2 : 0);
  }
}

TEST_F(TestAzureOptions, FlatBlobLookupStillMapsMissingContainerToNotFound) {
  std::atomic<int> requests{0};
  DelayedAzureServer server([&](const std::string& line) {
    EXPECT_NE(line.find("comp=list"), std::string::npos);
    if (++requests == 1) {
      return std::make_pair(BlobPermissionDenied(1), std::string());
    }
    return std::make_pair(
        std::string("HTTP/1.1 404 Not Found\r\nx-ms-error-code: ContainerNotFound\r\nContent-Length: 0\r\n"
                    "Connection: close\r\n\r\n"),
        std::string());
  });
  const auto fs = MakeBlobLookupFilesystem(LoopbackOptions(server, 5000));
  ASSERT_TRUE(fs.ok()) << fs.status();
  const auto info = (*fs)->GetFileInfo("container/blob");
  ASSERT_TRUE(info.ok()) << info.status();
  EXPECT_EQ(info->type(), FileType::NotFound);
  EXPECT_EQ(requests.load(), 2);
}

TEST_F(TestAzureOptions, FlatBlobLookupNeverRetriesTheUpload) {
  std::atomic<int> lists{0};
  std::atomic<int> puts{0};
  DelayedAzureServer server([&](const std::string& line) {
    if (line.starts_with("PUT ")) {
      return std::make_pair(BlobPermissionDenied(++puts), std::string());
    }
    EXPECT_NE(line.find("comp=list"), std::string::npos);
    return std::make_pair(++lists == 1 ? BlobPermissionDenied(1) : BlobListResponse(), std::string());
  });
  const auto fs = MakeBlobLookupFilesystem(LoopbackOptions(server, 5000));
  ASSERT_TRUE(fs.ok()) << fs.status();
  const auto stream = (*fs)->OpenOutputStream("container/blob", nullptr);
  ASSERT_FALSE(stream.ok());
  EXPECT_NE(stream.status().message().find("AuthorizationPermissionMismatch"), std::string::npos);
  EXPECT_EQ(lists.load(), 2);
  EXPECT_EQ(puts.load(), 1);
}

TEST_F(TestAzureOptions, FlatBlobLookupPreservesFinalDenial) {
  struct Case {
    bool workload_identity;
    bool force_flat;
    const char* code;
    int timeout_ms;
    int attempts;
    bool second_probe = false;
  };
  for (const auto& c : {
           Case{true, true, "AuthorizationPermissionMismatch", 0, 4},
           // One successful first lookup plus a shared budget of three retries across both lists.
           Case{true, true, "AuthorizationPermissionMismatch", 0, 5, true},
           Case{true, true, "AuthorizationPermissionMismatch", 250, 1},
           Case{true, true, "AuthorizationPermissionMismatch", 1250, 2},
           Case{true, true, "AuthorizationFailure", 5000, 1},
           Case{false, true, "AuthorizationPermissionMismatch", 5000, 1},
           Case{true, false, "AuthorizationPermissionMismatch", 5000, 1},
       }) {
    SCOPED_TRACE(::testing::Message() << c.code << " workload=" << c.workload_identity << " flat=" << c.force_flat
                                      << " timeout=" << c.timeout_ms);
    std::atomic<int> lists{0};
    DelayedAzureServer server([&](const std::string& line) {
      EXPECT_TRUE(line.starts_with("GET "));
      EXPECT_NE(line.find("comp=list"), std::string::npos);
      const auto attempt = ++lists;
      if (c.second_probe && attempt == 2) {
        return std::make_pair(BlobListResponse("blob.txt"), std::string());
      }
      return std::make_pair(BlobPermissionDenied(attempt, c.code), std::string());
    });
    const auto fs = MakeBlobLookupFilesystem(LoopbackOptions(server, c.timeout_ms), c.workload_identity, c.force_flat);
    ASSERT_TRUE(fs.ok()) << fs.status();
    TestAzureFileSystem::SetHierarchicalNamespaceSupport(
        **fs, static_cast<int>(internal::HierarchicalNamespaceSupport::kDisabled));
    const auto stream = (*fs)->OpenConditionalOutputStream("container/blob", nullptr);
    ASSERT_FALSE(stream.ok());
    const auto detail = ExtendStatusDetail::UnwrapStatus(stream.status());
    ASSERT_NE(detail, nullptr) << stream.status();
    EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorAccessDenied);
    EXPECT_FALSE(detail->retryable());
    EXPECT_EQ(lists.load(), c.attempts);
    EXPECT_NE(stream.status().message().find("request_id:denied-" + std::to_string(c.attempts)), std::string::npos);
  }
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

TEST_F(TestAzureOptions, ReadAndCopyPreserveSdkErrorMessagesAndClassification) {
  struct Case {
    TokenCallback error;
    const char* message;
    arrow::StatusCode status_code;
    std::optional<ExtendStatusCode> code;
  };
  const Case cases[] = {
      {[]() -> Azure::Core::Credentials::AccessToken {
         Azure::Storage::StorageException error("service failure details");
         error.StatusCode = Azure::Core::Http::HttpStatusCode::ServiceUnavailable;
         error.Message = "server diagnostic details";
         error.RequestId = "service-request-123";
         error.ClientRequestId = "client-request-123";
         throw error;
       },
       "service failure details", arrow::StatusCode::IOError, ExtendStatusCode::StorageTransientService},
      {[]() -> Azure::Core::Credentials::AccessToken {
         throw Azure::Core::Http::TransportException("network failure details");
       },
       "network failure details", arrow::StatusCode::IOError, ExtendStatusCode::StorageTransientNetwork},
      {[]() -> Azure::Core::Credentials::AccessToken {
         throw Azure::Core::Credentials::AuthenticationException("credential failure details");
       },
       "Azure authentication failed", arrow::StatusCode::IOError, std::nullopt},
      {[]() -> Azure::Core::Credentials::AccessToken {
         throw Azure::Core::RequestFailedException("copy failed details");
       },
       "copy failed details", arrow::StatusCode::IOError, std::nullopt},
      {[]() -> Azure::Core::Credentials::AccessToken { throw std::runtime_error("unexpected SDK details"); },
       "unexpected SDK details", arrow::StatusCode::UnknownError, std::nullopt},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.message);
    const auto options = WithCredentialError(c.error);
    auto fs_result = AzureFileSystem::Make(options);
    ASSERT_TRUE(fs_result.ok());
    auto file_result = fs_result.ValueOrDie()->OpenInputFile("container/file");
    ASSERT_TRUE(file_result.ok());
    uint8_t out = 0;
    // DownloadTo and CopyFile both have explicit plain RequestFailedException paths.
    const Status statuses[] = {
        file_result.ValueOrDie()->ReadAt(0, 1, &out).status(),
        fs_result.ValueOrDie()->CopyFile("container/file", "container/copy"),
    };
    for (const auto& status : statuses) {
      ASSERT_FALSE(status.ok());
      EXPECT_EQ(status.code(), c.status_code) << status;
      EXPECT_NE(status.message().find(c.message), std::string::npos) << status;
      if (c.code == ExtendStatusCode::StorageTransientService) {
        for (const auto* field : {"http_status=503", "server diagnostic details", "request_id:service-request-123"}) {
          EXPECT_NE(status.message().find(field), std::string::npos) << status;
        }
        EXPECT_EQ(status.message().find("client-request-123"), std::string::npos) << status;
      }
      const auto detail = ExtendStatusDetail::UnwrapStatus(status);
      if (c.code.has_value()) {
        ASSERT_NE(detail, nullptr) << status;
        EXPECT_EQ(detail->code(), *c.code);
        EXPECT_TRUE(detail->retryable());
      } else {
        EXPECT_EQ(detail, nullptr) << status;
      }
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
