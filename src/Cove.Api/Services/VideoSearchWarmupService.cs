using Cove.Data;
using Cove.Data.Services;
using Microsoft.EntityFrameworkCore;

namespace Cove.Api.Services;

internal sealed class VideoSearchWarmupService(
    IServiceScopeFactory scopes, MaintenanceState maintenance, ExactVideoSearch search,
    ILogger<VideoSearchWarmupService> logger) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        await Task.Delay(TimeSpan.FromSeconds(2), stoppingToken);
        while (!stoppingToken.IsCancellationRequested)
        {
            var ready = false;
            try
            {
                if (!maintenance.IsSchemaUnavailable)
                {
                    await using var scope = scopes.CreateAsyncScope();
                    var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
                    ready = db.Database.IsNpgsql() && await db.Database.CanConnectAsync(stoppingToken)
                        && !(await db.Database.GetPendingMigrationsAsync(stoppingToken)).Any();
                    if (ready) await search.RefreshAsync(stoppingToken);
                }
            }
            catch (Exception ex) when (!stoppingToken.IsCancellationRequested)
            {
                logger.LogWarning(ex, "Video search warmup will retry when the database is available");
            }
            await Task.Delay(TimeSpan.FromSeconds(ready ? 30 : 3), stoppingToken);
        }
    }
}
