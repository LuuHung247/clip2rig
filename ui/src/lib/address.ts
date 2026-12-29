/** Which list the reader came from, and the address of a video opened without a page load. */
const LIST = 'clip2rig.list'

export const keepListAddress = (address: string) => sessionStorage.setItem(LIST, address)
export const listAddress = () => sessionStorage.getItem(LIST) ?? '/'

/** An uploaded video gets the address it can be opened with again. "Back" then loads what was there before. */
export function openedAs(search: string) {
  window.history.pushState(null, '', search)
  window.addEventListener('popstate', () => { if (window.location.search !== search) window.location.reload() })
}
