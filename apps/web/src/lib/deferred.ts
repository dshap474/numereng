/** Keep early request failures handled until their UI boundary mounts. USAGE: defer(api.getExperiment(id)). */

// --------------------------------------------------------------------------- //
// Deferred route requests
// --------------------------------------------------------------------------- //
export function defer<T>(promise: Promise<T>): Promise<T> {
  void promise.catch(() => {});
  return promise;
}
