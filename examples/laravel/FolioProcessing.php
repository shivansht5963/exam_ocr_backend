<?php

declare(strict_types=1);

namespace App\Services;

use Illuminate\Support\Facades\Http;
use Illuminate\Support\Str;
use InvalidArgumentException;
use RuntimeException;

/**
 * Optional Laravel client for a paper already uploaded to Folio.
 * Place in app/Services. Supply the current teacher's Folio access token
 * from a server-side session. Never use a Kaggle or worker credential.
 *
 * $folio = app(\App\Services\FolioProcessing::class);
 * $state = $folio->queue($accessToken, $submissionId);
 * $state = $folio->status($accessToken, $submissionId);
 *
 * Start the Kaggle notebook separately. This client never starts a GPU.
 */
final class FolioProcessing
{
    private const API = 'https://folio-api-production-7aed2c0c.up.railway.app/v1';

    private function request(string $token, string $id)
    {
        if (!Str::isUuid($id) || trim($token) === '') {
            throw new InvalidArgumentException('A Folio submission UUID and teacher session are required.');
        }

        return Http::baseUrl(self::API)->withToken($token)->acceptJson()
            ->withoutRedirecting()->connectTimeout(10)->timeout(35);
    }

    private function read(string $token, string $id): array
    {
        $response = $this->request($token, $id)->get("submissions/{$id}");
        if (!$response->ok() || $response->json('id') !== $id) {
            throw new RuntimeException('Folio read failed. HTTP ' . $response->status());
        }
        // Keep this response private. It contains signed URLs.
        return $response->json();
    }

    public function status(string $token, string $id): string
    {
        return $this->read($token, $id)['state'];
    }

    public function queue(string $token, string $id): string
    {
        $paper = $this->read($token, $id);
        if ($paper['state'] !== 'UPLOADED') {
            return $paper['state'];
        }
        if (empty($paper['pages'])) {
            throw new RuntimeException('Attach pages in Folio before processing.');
        }
        $key = 'folio-' . $id . '-' . $paper['revision'];
        $response = $this->request($token, $id)
            ->withHeaders(['Idempotency-Key' => $key])
            ->withBody('{}', 'application/json')
            ->send('POST', "submissions/{$id}/process");
        if ($response->status() !== 202 || $response->json('submission_id') !== $id) {
            throw new RuntimeException('Folio queue request failed. HTTP ' . $response->status());
        }
        return $response->json('state');
    }
}
